"""Deepgram live streaming over WebSocket, mirroring Pipecat's DeepgramSTTService.

Pipecat 1.15 defaults (pipecat/services/deepgram/stt.py), reproduced as query
params: model nova-3-general, language en, encoding linear16, interim_results
true, punctuate true, smart_format false, numerals false, profanity_filter unset,
endpointing unset (Deepgram default). On VAD stop Pipecat sends
{"type":"Finalize"}; Deepgram answers with a Results message flagged
from_finalize=true, which we surface as `finalize_ack` [D17].

Why direct and not by wrapping Pipecat's service: the wrapper hides socket
timing behind frame queues; this adapter timestamps bytes at the socket. The
settings above must track production; `params` in the model config overrides.
"""
from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator
from urllib.parse import urlencode

import websockets

from ..clock import now_ns
from .base import AdapterError, TranscriptEvent, api_key

PIPECAT_DEFAULTS = {"model": "nova-3-general", "language": "en", "encoding": "linear16",
                    "channels": 1, "interim_results": "true", "punctuate": "true",
                    "smart_format": "false", "numerals": "false"}


class DeepgramAdapter:
    supports_forced_endpoint = True
    assembly = "append"           # each is_final Results is a new segment

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._key = api_key(cfg)
        self._q: asyncio.Queue[TranscriptEvent] = asyncio.Queue()
        self._ws = None
        self._reader = None
        self._keepalive = None

    async def open(self, sample_rate: int, context: dict) -> None:
        params = {**PIPECAT_DEFAULTS, **(self.cfg.get("params") or {}), "sample_rate": sample_rate}
        url = f"{self.cfg.get('url', 'wss://api.deepgram.com/v1/listen')}?{urlencode(params)}"
        try:
            self._ws = await websockets.connect(
                url, additional_headers={"Authorization": f"Token {self._key}"},
                max_size=None, compression=None, open_timeout=self.cfg["timeouts"]["connect_s"])
        except websockets.InvalidStatus as e:
            code = e.response.status_code
            raise AdapterError(f"deepgram handshake HTTP {code}", http_status=code,
                               retryable=code == 429) from e
        self._reader = asyncio.create_task(self._read())
        self._keepalive = asyncio.create_task(self._ka())

    async def _ka(self):
        # Pipecat sends KeepAlive while idle; we stream continuously, so this is a safety net.
        try:
            while True:
                await asyncio.sleep(5)
                await self._ws.send(json.dumps({"type": "KeepAlive"}))
        except Exception:
            pass

    async def _read(self):
        try:
            async for msg in self._ws:
                t = now_ns()
                if isinstance(msg, bytes):
                    continue
                m = json.loads(msg)
                typ = m.get("type")
                if typ == "Results":
                    alts = (m.get("channel") or {}).get("alternatives") or [{}]
                    text = (alts[0].get("transcript") or "").strip()
                    ff = bool(m.get("from_finalize"))
                    if m.get("is_final"):
                        if text:
                            await self._q.put(TranscriptEvent("final", text, t, from_finalize=ff, raw=m))
                        if ff:
                            await self._q.put(TranscriptEvent("finalize_ack", "", t, raw=None))
                    elif text:
                        await self._q.put(TranscriptEvent("partial", text, t))
                elif typ == "Error" or "err_code" in m:
                    await self._q.put(TranscriptEvent("error", json.dumps(m)[:300], t, raw=m))
        except websockets.ConnectionClosed as e:
            if e.code not in (1000, 1001):
                await self._q.put(TranscriptEvent("error", f"closed {e.code} {e.reason}", now_ns()))
        await self._q.put(TranscriptEvent("closed", "", now_ns()))

    async def send_audio(self, chunk: bytes) -> None:
        await self._ws.send(chunk)

    async def finalize(self) -> None:
        await self._ws.send(json.dumps({"type": "Finalize"}))

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            ev = await self._q.get()
            yield ev
            if ev.kind == "closed":
                return

    async def close(self) -> None:
        for t in (self._keepalive,):
            if t:
                t.cancel()
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "CloseStream"}))
                await asyncio.wait_for(self._reader, 3)
            except Exception:
                pass
            await self._ws.close()
