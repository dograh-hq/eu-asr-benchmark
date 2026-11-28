"""Streaming adapter for the local mock server (also the template for WS adapters)."""
from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

import websockets

from ..clock import now_ns
from .base import AdapterError, TranscriptEvent


class MockStreamAdapter:
    assembly = "append"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.supports_forced_endpoint = bool(cfg.get("forced_endpoint", True))
        self._q: asyncio.Queue[TranscriptEvent] = asyncio.Queue()
        self._ws = None
        self._reader = None

    async def open(self, sample_rate: int, context: dict) -> None:
        self._ws = await websockets.connect(self.cfg["url"], max_size=None, compression=None)
        await self._ws.send(json.dumps({
            "type": "session", "sample_id": context["sample_id"], "sample_rate": sample_rate,
            "text": context.get("mock_text"), "speech_end_s": context.get("speech_end_s"),
            "forced": self.supports_forced_endpoint}))
        ok = json.loads(await self._ws.recv())
        if ok.get("type") != "session_ok":
            raise AdapterError(f"mock session refused: {ok}")
        self._reader = asyncio.create_task(self._read())

    async def _read(self):
        try:
            async for msg in self._ws:
                t = now_ns()
                m = json.loads(msg)
                if m["type"] == "error":
                    await self._q.put(TranscriptEvent("error", str(m.get("code")), t, raw=m))
                elif m["type"] in ("partial", "final", "finalize_ack"):
                    await self._q.put(TranscriptEvent(m["type"], m.get("text", ""), t,
                                                      from_finalize=m.get("from_finalize", False)))
        except websockets.ConnectionClosed:
            pass
        await self._q.put(TranscriptEvent("closed", "", now_ns()))

    async def send_audio(self, chunk: bytes) -> None:
        await self._ws.send(chunk)

    async def finalize(self) -> None:
        await self._ws.send(json.dumps({"type": "finalize"}))

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            ev = await self._q.get()
            yield ev
            if ev.kind == "closed":
                return

    async def close(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "close"}))
            except Exception:
                pass
            await self._ws.close()
        if self._reader:
            self._reader.cancel()
