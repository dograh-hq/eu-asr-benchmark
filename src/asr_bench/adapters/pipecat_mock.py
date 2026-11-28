"""A real Pipecat `WebsocketSTTService` that speaks the local mock server's protocol.

It lets the Pipecat path be calibrated against the same mock as the native
adapters (configs/models/mock-pipecat.yaml): any difference in measured
`from_finalize_ms` is the cost of the Pipecat hop. It follows the pattern of
Pipecat's Deepgram service: finalize on `VADUserStoppedSpeakingFrame` with
request_finalize(), confirm_finalize() when the vendor flags from_finalize.
Protocol: see mock_server.py.
"""
from __future__ import annotations

import json

from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.utils.time import time_now_iso8601


class MockPipecatSTTService(WebsocketSTTService):
    def __init__(self, *, url: str, sample_id: str = "", text: str | None = None,
                 speech_end_s: float | None = None, forced: bool = True, **kwargs):
        super().__init__(settings=STTSettings(model="mock", language=None),
                         ttfs_p99_latency=0.5, **kwargs)
        self._url = url
        self._session = {"type": "session", "sample_id": sample_id, "text": text,
                         "speech_end_s": speech_end_s, "forced": forced}
        self._forced = forced
        self._receive_task = None

    async def setup(self, setup):
        await super().setup(setup)
        await self._connect()

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()
        if self._websocket and not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            self._websocket = await self._websocket_connect(self._url, max_size=None,
                                                            compression=None)
            self._session["sample_rate"] = self.sample_rate
            await self._websocket.send(json.dumps(self._session))
            ok = json.loads(await self._websocket.recv())
            if ok.get("type") != "session_ok":
                raise ConnectionError(f"mock session refused: {ok}")
            await self._call_event_handler("on_connected")
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"Unable to connect to mock: {e}", exception=e)

    async def _disconnect_websocket(self):
        ws, self._websocket = self._websocket, None
        if ws is not None:
            try:
                await ws.send(json.dumps({"type": "close"}))
            except Exception:
                pass
            await ws.close()

    async def run_stt(self, audio: bytes):
        if self._websocket is not None:
            await self._websocket.send(audio)
        yield None

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStoppedSpeakingFrame) and self._forced and self._websocket:
            self.request_finalize()
            await self._websocket.send(json.dumps({"type": "finalize"}))

    async def _receive_messages(self):
        async for msg in self._websocket:
            m = json.loads(msg)
            typ = m.get("type")
            if typ == "partial":
                await self.push_frame(InterimTranscriptionFrame(
                    m.get("text", ""), "", time_now_iso8601()))
            elif typ == "final":
                if m.get("from_finalize"):
                    self.confirm_finalize()
                await self.push_frame(TranscriptionFrame(
                    m.get("text", ""), "", time_now_iso8601(), result=m))
            elif typ == "error":
                await self.push_error(error_msg=f"mock error {m.get('code')}")
