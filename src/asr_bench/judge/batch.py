"""Send judge requests through the Anthropic Message Batches API (50% of the normal price).

The judges call `client.messages.create(**payload)` and await one reply. BatchingClient
keeps that interface, so neither judge changes and the vendored Pipecat judge stays
verbatim: each call is queued, queued calls go to the API as one batch, and each
caller gets its own Message back when the batch ends. A multi-turn judge (the
Pipecat judge's tool round-trip) simply sends its next turn in the next batch.

Flush rule: a batch goes out when no new request arrived for `quiet_s`, when the
oldest queued request waited `max_wait_s`, or when `max_batch` requests are queued.
Results come back in any order and are matched by custom_id, never by position.
A request that ends errored / expired / canceled raises BatchItemFailed for its caller;
the judges treat that like any other failed call (retry, then leave the item unjudged).

Batches cannot carry max_tokens=0, so preflight (key, credits, model, cache warm-up)
always uses the real client; enable_batch() swaps the client in after preflight.
"""
from __future__ import annotations

import asyncio
import itertools
import time
from typing import Any

BATCH_PRICE_FACTOR = 0.5          # Batch API price = 50% of the normal price, every token type


class BatchItemFailed(RuntimeError):
    """One batch request ended without a message (errored, expired or canceled)."""


def _plain(x: Any) -> Any:
    """SDK objects (e.g. response.content replayed as an assistant turn) -> plain JSON data."""
    if hasattr(x, "model_dump"):
        return x.model_dump(mode="json", exclude_none=True)
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


class _Messages:
    def __init__(self, owner: "BatchingClient"):
        self._owner = owner

    async def create(self, **payload) -> Any:
        return await self._owner.submit(payload)


class BatchingClient:
    def __init__(self, client, quiet_s: float = 5.0, max_wait_s: float = 60.0,
                 max_batch: int = 10_000, poll_s: float = 30.0, progress=print):
        self.client = client
        self.quiet_s, self.max_wait_s, self.max_batch, self.poll_s = quiet_s, max_wait_s, max_batch, poll_s
        self.progress = progress
        self.messages = _Messages(self)
        self._queue: list[tuple[str, dict, asyncio.Future]] = []
        self._ids = itertools.count()
        self._first_t = self._last_t = 0.0
        self._flusher: asyncio.Task | None = None
        self.batches: list[str] = []          # batch ids sent, for the log and for support
        self.ended = 0                        # batches that came back (for asr-bench watch)
        self.items_failed = 0                 # requests that ended errored/expired/canceled

    async def submit(self, payload: dict) -> Any:
        if payload.get("stream") or payload.get("max_tokens") == 0:
            raise ValueError("a batch request cannot stream or use max_tokens=0")
        fut = asyncio.get_running_loop().create_future()
        now = time.monotonic()
        if not self._queue:
            self._first_t = now
        self._last_t = now
        self._queue.append((f"j{next(self._ids)}", _plain(payload), fut))
        if self._flusher is None or self._flusher.done():
            self._flusher = asyncio.create_task(self._flush_when_ready())
        return await fut

    async def _flush_when_ready(self) -> None:
        while self._queue:
            now = time.monotonic()
            if (len(self._queue) >= self.max_batch or now - self._last_t >= self.quiet_s
                    or now - self._first_t >= self.max_wait_s):
                take, self._queue = self._queue[: self.max_batch], self._queue[self.max_batch:]
                if self._queue:
                    self._first_t = self._last_t = time.monotonic()
                asyncio.create_task(self._run_batch(take))
                continue
            await asyncio.sleep(min(0.5, self.quiet_s))

    async def _run_batch(self, take: list[tuple[str, dict, asyncio.Future]]) -> None:
        futs = {cid: fut for cid, _, fut in take}
        try:
            b = await self.client.messages.batches.create(
                requests=[{"custom_id": cid, "params": p} for cid, p, _ in take])
            self.batches.append(b.id)
            self.progress(f"judge batch {b.id}: {len(take)} requests sent")
            while getattr(b, "processing_status", "ended") != "ended":
                await asyncio.sleep(self.poll_s)
                b = await self.client.messages.batches.retrieve(b.id)
            res = self.client.messages.batches.results(b.id)
            if asyncio.iscoroutine(res):
                res = await res
            if hasattr(res, "__aiter__"):
                entries = [e async for e in res]
            else:
                entries = list(res)
            for e in entries:
                fut = futs.pop(e.custom_id, None)
                if fut is None or fut.done():
                    continue
                if e.result.type == "succeeded":
                    fut.set_result(e.result.message)
                else:
                    detail = getattr(getattr(e.result, "error", None), "type", "") or ""
                    self.items_failed += 1
                    fut.set_exception(BatchItemFailed(f"batch request {e.result.type} {detail}".strip()))
            self.ended += 1
            self.progress(f"judge batch {b.id}: ended")
        except Exception as e:                 # the whole batch failed: every caller gets the error
            for fut in futs.values():
                if not fut.done():
                    fut.set_exception(e)
            return
        for fut in futs.values():              # no result line for this request
            if not fut.done():
                fut.set_exception(BatchItemFailed("batch ended without a result for this request"))


def enable_batch(evaluator, batcher: BatchingClient) -> list:
    """Route an evaluator's Anthropic calls through `batcher` and set its price factor.
    Works on SemanticWEREvaluator, MultilingualJudge and JudgeRouter. Returns the judges
    switched. Call after preflight (a batch cannot carry the max_tokens=0 warm-up)."""
    switched = []
    for j in _judges(evaluator):
        if hasattr(j, "_ev"):                          # vendored Pipecat judge wrapper
            j._ev.client = batcher
        elif getattr(j, "provider", "") == "anthropic":
            j.backend.client = batcher
        else:
            continue                                   # OpenAI-compatible judges stay real-time
        j.price_factor = BATCH_PRICE_FACTOR
        j.batch = True
        switched.append(j)
    return switched


def _judges(evaluator) -> list:
    if hasattr(evaluator, "judges"):                   # JudgeRouter: every distinct judge
        return evaluator.judges()
    return [evaluator]
