"""Gladia live STT that ends a session the way Gladia documents it (2026-11-24).

Pipecat 1.15 `GladiaSTTService.stop()` sends `{"type": "stop_recording"}` and then
tears the socket down at once (cancel the receive task, `websocket.close()` with a
2 s close timeout). `cancel()` and `cleanup()` send no stop_recording at all.
Gladia's contract is different: after stop_recording the server post-processes,
sends the trailing transcripts, and closes the socket itself with code 1000; the
client waits for that close. A session not closed that way stays "processing"
server-side and holds one of the account's concurrent-session slots. In the
2026-11-24 production run, 30 stalled sessions filled the 30-slot quota and every
later connect failed with 429 "Maximum number of concurrent sessions reached".

    stop(EndFrame)
      _disconnecting = True        Gladia's 1000 close is then "ended during disconnect",
                                   not an error and not a reconnect (websocket_service)
      keepalive cancelled          no empty audio chunk after stop_recording
      send stop_recording
      wait <= stop_wait_s          the receive task keeps pushing trailing finals
        for the receive task       downstream; it ends when Gladia closes the socket
      stop_outcome = {...}         server_closed | timeout | closed_unclean | ...
      WebsocketSTTService.stop     the normal teardown (socket already closed: no-op)

`stop_outcome` is read by the Pipecat adapter: anything but `server_closed` (or
`no_socket`, nothing to wait for) is reported as an error event, so a session whose
transcript may be truncated is never stored as ok. `timeout` is the vendor stall.
"""
from __future__ import annotations

import asyncio
import json
import time

from loguru import logger
from pipecat.services.gladia.stt import GladiaSTTService
from pipecat.services.stt_service import WebsocketSTTService
from websockets.protocol import State

STOP_RECORDING = json.dumps({"type": "stop_recording"})


class DrainingGladiaSTTService(GladiaSTTService):
    """GladiaSTTService whose stop() waits for Gladia to close the session."""

    stop_outcome: dict | None = None     # class default: the adapter tests hasattr()

    def __init__(self, *, stop_wait_s: float = 20.0, **kwargs):
        super().__init__(**kwargs)
        self._stop_wait_s = float(stop_wait_s)
        self.stop_outcome = None

    def _socket_open(self) -> bool:
        ws = self._websocket
        return ws is not None and ws.state is State.OPEN

    async def stop(self, frame):
        self.stop_outcome = await self._stop_recording_and_wait(self._stop_wait_s)
        # Skip GladiaSTTService.stop: it would send stop_recording a second time
        # when the wait timed out. The websocket teardown is the same.
        await WebsocketSTTService.stop(self, frame)

    async def cancel(self, frame):
        await self._send_stop_recording_best_effort()
        await super().cancel(frame)

    async def cleanup(self):
        await self._send_stop_recording_best_effort()
        await super().cleanup()

    async def _send_stop_recording_best_effort(self) -> None:
        """Cancel/cleanup path: release the server session, do not wait."""
        if not self._socket_open():
            return
        self._disconnecting = True
        try:
            await asyncio.wait_for(self._websocket.send(STOP_RECORDING), 1.0)
        except Exception as e:                       # the socket is going away anyway
            logger.debug(f"{self} stop_recording on cancel/cleanup failed: {e}")

    async def _stop_recording_and_wait(self, wait_s: float) -> dict:
        t0 = time.monotonic()
        out: dict = {"session_id": self._session_id, "wait_s": wait_s}
        ws, task = self._websocket, self._receive_task
        if not self._socket_open():
            out.update(result="no_socket", wait_ms=0.0)
            return out
        # Before the send: Gladia may close as soon as it has the message.
        self._disconnecting = True
        await self._cancel_keepalive_task()
        try:
            await ws.send(STOP_RECORDING)
        except Exception as e:
            out.update(result="send_failed", error=f"{type(e).__name__}: {e}"[:300],
                       wait_ms=(time.monotonic() - t0) * 1e3)
            return out
        if task is None:
            out.update(result="no_receive_task", wait_ms=(time.monotonic() - t0) * 1e3)
            return out
        done, _ = await asyncio.wait({task}, timeout=wait_s)
        out["wait_ms"] = (time.monotonic() - t0) * 1e3
        code = getattr(ws, "close_code", None)
        out["close_code"] = code
        reason = getattr(ws, "close_reason", None)
        if reason:
            out["close_reason"] = str(reason)[:200]
        if not done:
            out["result"] = "timeout"
            logger.warning(f"{self} Gladia did not close the session within {wait_s}s "
                           f"of stop_recording")
        elif code == 1000:
            out["result"] = "server_closed"
        else:
            out["result"] = "closed_unclean"
        return out
