"""Live VAD in worker processes [D7], so Silero never competes with the timing loop.

    event loop ──push(sid, chunk)──► mp.Queue[w] ──► worker w: OffsetVad per sid
                                                        │ only when an event fires,
    stream queue ◄──call_soon_threadsafe── reader ◄── mp.Queue(out) ◄─┘ and on end

A stream is pinned to one worker (its VAD state lives there; frames stay in
order). perf_counter_ns is system-wide (QPC on Windows, CLOCK_MONOTONIC on
Linux), so worker timestamps are comparable with the loop's.
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import threading

_CURRENT: "VadPool | None" = None


def current() -> "VadPool | None":
    return _CURRENT


def _worker(inq, outq, warm):
    import asr_bench  # noqa: F401  quiet loguru before pipecat loads
    from ..clock import now_ns
    from .vad import VadEvent, acquire, prewarm, release
    for sr, stop, n in warm:
        prewarm(sr, stop, n)
    outq.put(("ready",))
    streams = {}
    while True:
        msg = inq.get()
        if msg is None:
            return
        op, sid = msg[0], msg[1]
        if op == "open":
            streams[sid] = acquire(msg[2], msg[3])
        elif op == "feed":
            v = streams.get(sid)
            if v is None:
                continue
            start = now_ns()
            evs = v.feed(msg[2])
            if evs:
                fin = now_ns()
                outq.put(("ev", sid, [(e.kind, e.audio_offset_s) for e in evs], msg[3], start, fin))
        elif op == "end":
            outq.put(("end", sid))
        elif op == "close":
            v = streams.pop(sid, None)
            if v is not None:
                release(v)


def default_workers() -> int:
    """CPU-bound, but each worker holds Pipecat + Silero (~250 MB): cap by free RAM,
    keeping ~700 MB for the run itself. ASR_BENCH_VAD_WORKERS overrides."""
    import psutil
    if os.environ.get("ASR_BENCH_VAD_WORKERS"):
        return max(1, int(os.environ["ASR_BENCH_VAD_WORKERS"]))
    by_ram = int((psutil.virtual_memory().available - 700 * 2**20) / (400 * 2**20))
    return max(1, min((os.cpu_count() or 2) - 2, 6, by_ram))


class VadPool:
    def __init__(self, workers: int | None = None, warm: list[tuple[int, float, int]] = ()):
        n = workers or default_workers()
        ctx = mp.get_context("spawn")
        self._out = ctx.Queue()
        self._ins = [ctx.Queue() for _ in range(n)]
        per = [(sr, stop, max(1, k // n + 1)) for sr, stop, k in warm]
        self._procs = [ctx.Process(target=_worker, args=(q, self._out, per), daemon=True)
                       for q in self._ins]
        for p in self._procs:
            p.start()
        for _ in self._procs:            # wait until every worker has loaded Silero
            self._out.get()
        self._ids = itertools.count()
        self._cb: dict[int, callable] = {}
        self._worker_of: dict[int, int] = {}
        self._reader = threading.Thread(target=self._read, daemon=True, name="vad-reader")
        self._reader.start()
        self.workers = n

    def _read(self):
        from .vad import VadEvent
        while True:
            msg = self._out.get()
            if msg is None:
                return
            cb = self._cb.get(msg[1])
            if cb is None:
                continue
            if msg[0] == "end":
                cb(None)
            elif msg[0] == "ev":
                _, _, evs, enq, start, fin = msg
                for kind, off in evs:
                    cb(VadEvent(kind, off, enq, start, fin))

    def open(self, sample_rate: int, stop_secs: float, callback) -> int:
        sid = next(self._ids)
        w = sid % len(self._ins)
        self._worker_of[sid], self._cb[sid] = w, callback
        self._ins[w].put(("open", sid, sample_rate, stop_secs))
        return sid

    def feed(self, sid: int, pcm: bytes, enqueue_ns: int) -> None:
        self._ins[self._worker_of[sid]].put(("feed", sid, pcm, enqueue_ns))

    def end(self, sid: int) -> None:
        self._ins[self._worker_of[sid]].put(("end", sid))

    def close(self, sid: int) -> None:
        w = self._worker_of.pop(sid, None)
        self._cb.pop(sid, None)
        if w is not None:
            self._ins[w].put(("close", sid))

    def shutdown(self) -> None:
        for q in self._ins:
            q.put(None)
        self._out.put(None)
        for p in self._procs:
            p.join(timeout=5)


def start(workers: int | None = None, warm=()) -> VadPool:
    global _CURRENT
    if _CURRENT is None:
        _CURRENT = VadPool(workers, list(warm))
    return _CURRENT


def stop() -> None:
    global _CURRENT
    if _CURRENT is not None:
        _CURRENT.shutdown()
        _CURRENT = None
