"""Local mock STT server, run on its own thread and event loop.

It sits on a separate loop so the harness under load cannot slow it down: what
`calibrate` measures is the harness, not the mock.

WebSocket (streaming), one session per connection:
  client -> {"type":"session","sample_id","text","speech_end_s","segments":[...]}
  client -> binary PCM16 chunks, {"type":"finalize"}, {"type":"close"}
  server -> {"type":"partial"|"final","text",["from_finalize"]}, {"type":"finalize_ack"}
  Natural endpointing: when received audio time passes speech_end_s +
  endpoint_delay_s, the server emits the finals by itself.

HTTP (batch), OpenAI-compatible: POST /v1/audio/transcriptions (multipart) and
POST /v1/chat/completions. Transcript chosen by the X-Mock-Sample header.

Behaviour knobs (per server): delay_s, jitter_s, fail_rate, rate_429, timeout_rate,
seed. Per-sample overrides via `overrides[sample_id]` for the golden fixture.
"""
from __future__ import annotations

import asyncio
import json
import random
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@dataclass
class MockBehaviour:
    delay_s: float = 0.15
    jitter_s: float = 0.0
    fail_rate: float = 0.0
    rate_429: float = 0.0
    timeout_rate: float = 0.0
    endpoint_delay_s: float = 0.3
    segment_gap_s: float = 0.0
    seed: int = 7
    overrides: dict = field(default_factory=dict)   # sample_id -> {delay_s, outcome, segments}


class MockServer:
    def __init__(self, behaviour: MockBehaviour, texts: dict[str, str] | None = None):
        self.b = behaviour
        self.texts = texts or {}
        self._rng = random.Random(behaviour.seed)
        self._lock = threading.Lock()
        self.ws_port: int | None = None
        self.http_port: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()

    # ------------------------------------------------------------- decisions
    def _decide(self, sample_id: str) -> tuple[str, float, list[str] | None]:
        ov = self.b.overrides.get(sample_id, {})
        with self._lock:
            r = self._rng.random()
            jit = self._rng.uniform(-self.b.jitter_s, self.b.jitter_s) if self.b.jitter_s else 0.0
        outcome = ov.get("outcome")
        if outcome is None:
            if r < self.b.timeout_rate:
                outcome = "timeout"
            elif r < self.b.timeout_rate + self.b.rate_429:
                outcome = "429"
            elif r < self.b.timeout_rate + self.b.rate_429 + self.b.fail_rate:
                outcome = "error"
            else:
                outcome = "ok"
        delay = max(0.0, ov.get("delay_s", self.b.delay_s) + jit)
        return outcome, delay, ov.get("segments")

    # ------------------------------------------------------------ websocket
    async def _ws_handler(self, ws):
        session, audio_s, sr, finals_sent, outcome = {}, 0.0, 16000, False, "ok"
        delay, segs, tasks = 0.0, None, []

        async def emit_finals(after: float, from_finalize: bool):
            await asyncio.sleep(after)
            if outcome == "timeout":
                return
            if outcome in ("error", "429"):
                await ws.send(json.dumps({"type": "error", "code": 429 if outcome == "429" else 500}))
                return
            parts = segs or [session.get("text", "")]
            for i, p in enumerate(parts):
                if i and self.b.segment_gap_s:
                    await asyncio.sleep(self.b.segment_gap_s)
                await ws.send(json.dumps({"type": "final", "text": p,
                                          "from_finalize": from_finalize and i == len(parts) - 1}))
            if from_finalize:
                await ws.send(json.dumps({"type": "finalize_ack"}))

        try:
            async for msg in ws:
                if isinstance(msg, bytes):
                    audio_s += len(msg) / 2 / sr
                    end = session.get("speech_end_s")
                    if (not finals_sent and not session.get("forced") and end is not None
                            and audio_s >= end + self.b.endpoint_delay_s):
                        finals_sent = True
                        tasks.append(asyncio.create_task(emit_finals(delay, False)))
                    continue
                m = json.loads(msg)
                if m["type"] == "session":
                    session = m
                    sr = int(m.get("sample_rate", 16000))
                    sid = m.get("sample_id", "")
                    session.setdefault("text", self.texts.get(sid, ""))
                    outcome, delay, segs = self._decide(sid)
                    await ws.send(json.dumps({"type": "session_ok"}))
                elif m["type"] == "finalize" and not finals_sent:
                    finals_sent = True
                    tasks.append(asyncio.create_task(emit_finals(delay, True)))
                elif m["type"] == "close":
                    break
        except Exception:
            pass
        finally:
            for t in tasks:
                t.cancel()

    # ----------------------------------------------------------------- http
    def _http_handler_cls(self):
        server = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"     # keep-alive, like a real vendor endpoint
            # Headers and body go out as two small writes. With Nagle on, the body waits
            # for the client's delayed ACK (40 ms on Linux): calibrate saw a 43 ms P95 at
            # 32 batch streams on Amazon Linux. Real endpoints set TCP_NODELAY; so do we.
            disable_nagle_algorithm = True

            def log_message(self, *a):  # silence
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                self.rfile.read(n)
                sid = self.headers.get("X-Mock-Sample", "")
                outcome, delay, segs = server._decide(sid)
                text = " ".join(segs) if segs else server.texts.get(sid, "")
                if outcome == "timeout":
                    time.sleep(60)
                    return
                time.sleep(delay)
                if outcome in ("429", "error"):
                    code = 429 if outcome == "429" else 500
                    data = json.dumps({"error": outcome}).encode()
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if self.path.endswith("/chat/completions"):
                    body = {"choices": [{"message": {"content": text}}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
                else:
                    body = {"text": text}
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        return H

    # ------------------------------------------------------------ lifecycle
    def start(self) -> "MockServer":
        import websockets
        self._http = ThreadingHTTPServer(("127.0.0.1", 0), self._http_handler_cls())
        self._http.daemon_threads = True
        self.http_port = self._http.server_address[1]
        threading.Thread(target=self._http.serve_forever, daemon=True, name="mock-http").start()

        def run():
            from ..pipeline.loop import new_loop
            self._loop = new_loop()
            asyncio.set_event_loop(self._loop)

            async def main():
                self._ws = await websockets.serve(self._ws_handler, "127.0.0.1", 0,
                                                  max_size=None, compression=None)
                self.ws_port = self._ws.sockets[0].getsockname()[1]
                self._ready.set()
                await self._ws.wait_closed()
            self._loop.run_until_complete(main())

        threading.Thread(target=run, daemon=True, name="mock-ws").start()
        self._ready.wait(10)
        return self

    def stop(self) -> None:
        self._http.shutdown()
        if self._loop:
            self._loop.call_soon_threadsafe(self._ws.close)

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.ws_port}"

    @property
    def http_url(self) -> str:
        return f"http://127.0.0.1:{self.http_port}/v1"


# ------------------------------------------------------------ separate process
def _serve(behaviour: dict, texts: dict, q) -> None:
    srv = MockServer(MockBehaviour(**behaviour), texts).start()
    q.put((srv.ws_port, srv.http_port))
    threading.Event().wait()


class MockProcess:
    """The mock in its own process, so it never shares a GIL with the harness.
    Used by calibrate and timed runs; tests use the in-process MockServer."""

    def __init__(self, behaviour: MockBehaviour, texts: dict[str, str] | None = None):
        import multiprocessing as mp
        from dataclasses import asdict
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        self._p = ctx.Process(target=_serve, args=(asdict(behaviour), texts or {}, q), daemon=True)

        self._p.start()
        self.ws_port, self.http_port = q.get(timeout=60)

    ws_url = MockServer.ws_url
    http_url = MockServer.http_url

    def stop(self) -> None:
        self._p.terminate()
        self._p.join(timeout=5)
