"""Gladia session teardown (2026-11-24): stop waits for Gladia's own close, a session
Gladia never closes is a vendor_stall, the session id is always stored, and a 429 at
connect backs off instead of failing at once. Fakes only: no network, no keys."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import yaml
from websockets.protocol import State

pytest.importorskip("pipecat.services.gladia.stt")

from asr_bench.adapters.base import build                       # noqa: E402
from asr_bench.adapters.gladia_stt import DrainingGladiaSTTService  # noqa: E402
from asr_bench.adapters.pipecat_service import close_timeout_s   # noqa: E402
from asr_bench.metrics import latency as L                      # noqa: E402
from asr_bench.pipeline import loop                             # noqa: E402
from asr_bench.pipeline.session import (SessionSpec, close_wait_s, is_quota_error,  # noqa: E402
                                        run_session)
from asr_bench.retry import is_retryable                        # noqa: E402
from asr_bench.runner import ROOT, load_model_config            # noqa: E402

KEY_ENV = "FAKE_GLADIA_KEY"
QUOTA_LEFT = [0]          # how many more session inits answer 429


def _transcript(text: str) -> str:
    return json.dumps({"type": "transcript",
                       "data": {"is_final": True, "utterance": {"text": text, "language": "en"}}})


class FakeWS:
    """Gladia's live socket. `clean`: on stop_recording, send the trailing finals and
    close with 1000. `stall`: never answer stop_recording (the 2026-11-24 failure)."""

    def __init__(self, mode: str, early: str | None, trailing: list[str]):
        self.state = State.OPEN
        self.close_code = None
        self.close_reason = ""
        self.sent: list[dict] = []
        self._q: asyncio.Queue = asyncio.Queue()
        self._mode, self._early, self._trailing = mode, early, trailing
        self._chunks = 0

    async def send(self, msg):
        d = json.loads(msg)
        self.sent.append(d)
        if d["type"] == "audio_chunk" and d["data"]["chunk"]:
            self._chunks += 1
            if self._early and self._chunks == 10:
                self._q.put_nowait(_transcript(self._early))
        if d["type"] == "stop_recording" and self._mode == "clean":
            asyncio.get_running_loop().create_task(self._post_process())

    async def _post_process(self):
        for t in self._trailing:
            await asyncio.sleep(0.05)
            self._q.put_nowait(_transcript(t))
        await asyncio.sleep(0.05)
        self.close_code = 1000           # the server closes the session
        self._q.put_nowait(None)

    async def close(self, code=1000, reason=""):
        if self.close_code is None:
            self.close_code = code
        self.state = State.CLOSED
        self._q.put_nowait(None)

    async def ping(self):
        return None

    def __aiter__(self):
        return self

    async def __anext__(self):
        m = await self._q.get()
        if m is None:
            self.state = State.CLOSED
            raise StopAsyncIteration
        return m


class FakeGladia(DrainingGladiaSTTService):
    """The real Gladia service code, with the HTTP session init and the socket faked."""

    def __init__(self, *, ws_mode="clean", early="first part", trailing=("second part",), **kw):
        super().__init__(**kw)
        self._fake = (ws_mode, early, list(trailing))
        self.ws: FakeWS | None = None

    async def _setup_gladia(self, settings):
        if QUOTA_LEFT[0] > 0:
            QUOTA_LEFT[0] -= 1
            raise Exception(f"{self} Failed to initialize Gladia session: 429 - "
                            '{"message":"Maximum number of concurrent sessions reached"}')
        return {"url": "wss://fake.gladia/live", "id": "gl-sess-1"}

    async def _websocket_connect(self, uri, **kwargs):
        self.ws = FakeWS(*self._fake)
        return self.ws


FAKE = f"{__name__}.FakeGladia"


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "dummy-not-a-key")
    QUOTA_LEFT[0] = 0


def _cfg(**init):
    return {"mode": "streaming", "adapter": "pipecat_service", "service": FAKE,
            "api_key_env": KEY_ENV, "forced_endpoint": False, "timeouts": {"connect_s": 5},
            "init": {"stop_wait_s": 2.0, **init}, "close_timeout_s": 4,
            "drain_finals_on_close": True, "connect_backoff_s": [0.01, 0.01, 0.01]}


@pytest.fixture(scope="module")
def sample(mini_dataset):
    from asr_bench.datasets.audio import read_pcm16
    from asr_bench.datasets.manifest import read_manifest
    s = read_manifest(mini_dataset / "manifest.jsonl")[0]
    pcm, sr = read_pcm16(mini_dataset / s.audio["native"])
    return s, pcm, sr


def _spec(sample):
    s, pcm, sr = sample
    return SessionSpec(s.id, "native", pcm, sr, s.vad["native"].final_stop_s, s.reference,
                       drain_quiet_s=0.4)


def _run(cfg, sample):
    return loop.run(run_session(cfg, _spec(sample)))


# ------------------------------------------------------------------ service + adapter
async def test_stop_waits_for_server_close_and_collects_trailing_finals():
    ad = build(_cfg(trailing=["second part", "third part"]))
    await ad.open(16000, {"sample_id": "s1"})
    for _ in range(12):
        await ad.send_audio(bytes(640))
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.1)
    await ad.close()
    evs = [e async for e in ad.events()]
    finals = [e.text for e in evs if e.kind == "final"]
    assert finals == ["first part", "second part", "third part"]
    assert "error" not in [e.kind for e in evs]      # the 1000 close is not an error
    ws = ad._svc.ws
    assert [m["type"] for m in ws.sent].count("stop_recording") == 1
    assert ws.close_code == 1000
    so = ad.session_meta()["stop"]
    assert so["result"] == "server_closed" and so["session_id"] == "gl-sess-1"
    assert so["wait_ms"] < 2000


async def test_stop_timeout_is_a_vendor_stall_error_event():
    ad = build(_cfg(ws_mode="stall", stop_wait_s=0.3))
    await ad.open(16000, {})
    for _ in range(12):
        await ad.send_audio(bytes(640))
    await asyncio.sleep(0.1)
    await ad.close()
    evs = [e async for e in ad.events()]
    errs = [e for e in evs if e.kind == "error"]
    assert len(errs) == 1 and errs[0].raw["error_class"] == "vendor_stall"
    assert errs[0].raw["stop"]["result"] == "timeout"
    assert "gl-sess-1" in errs[0].text                  # session id in the stored error text
    # the socket still got torn down after the bounded wait
    assert ad._svc.ws.state is State.CLOSED


async def test_close_timeout_shorter_than_stop_is_a_stall():
    cfg = _cfg(ws_mode="stall", stop_wait_s=5.0)
    cfg["close_timeout_s"] = 0.2
    ad = build(cfg)
    await ad.open(16000, {})
    await ad.close()
    errs = [e for e in [e async for e in ad.events()] if e.kind == "error"]
    assert errs and errs[0].raw["error_class"] == "vendor_stall"


async def test_cancel_and_cleanup_send_stop_recording_when_open():
    from pipecat.frames.frames import CancelFrame
    ad = build(_cfg(ws_mode="stall"))
    await ad.open(16000, {})
    ws = ad._svc.ws
    await ad._svc.cancel(CancelFrame())
    assert [m["type"] for m in ws.sent].count("stop_recording") == 1
    await ad.close()

    ad2 = build(_cfg(ws_mode="stall"))
    await ad2.open(16000, {})
    ws2 = ad2._svc.ws
    await ad2._svc.cleanup()
    assert [m["type"] for m in ws2.sent].count("stop_recording") == 1
    ad2._started = False                 # already torn down; close only emits "closed"
    await ad2.close()


# ------------------------------------------------------------------------ full session
def test_session_counts_trailing_finals_and_records_session_id(sample):
    r = _run(_cfg(), sample)
    assert r["status"] == "ok", r["error"]
    assert r["text"] == "first part second part"
    ts, raw = r["timestamps"], r["raw"]
    assert raw["vendor_ids"]["session_id"] == "gl-sess-1"
    assert raw["stop"]["result"] == "server_closed"
    assert raw["trailing_finals"] == 1
    finals = [e for e in r["events"] if e[0] == "final"]
    assert [e[1] for e in finals] == ["first part", "second part"]
    assert "closed" not in [e[0] for e in r["events"]]
    # latency: the trailing final counts with its own arrival time, nothing from the close
    last = finals[-1][2]
    assert ts["close_start_ns"] <= last <= ts["close_end_ns"]
    m = L.compute("streaming", ts, r["events"])
    assert m["ttfs_ms"] == (last - ts["speech_end_ns"]) / 1e6
    assert m["first_final_ms"] == (finals[0][2] - ts["speech_end_ns"]) / 1e6


def test_session_stall_is_vendor_stall_and_retryable(sample):
    r = _run(_cfg(ws_mode="stall", stop_wait_s=0.3), sample)
    assert r["status"] == "vendor_stall", (r["status"], r["error"])
    assert r["text"] == "first part"                    # truncated: never scored as ok
    assert r["raw"]["stop"]["result"] == "timeout"
    assert r["raw"]["vendor_ids"]["session_id"] == "gl-sess-1"
    assert is_retryable(r["status"], r["http_status"])
    from asr_bench.watch import classify_error
    assert classify_error(r["status"], r["http_status"], r["error"]) == "timeout"


def test_429_at_connect_backs_off_then_succeeds(sample):
    QUOTA_LEFT[0] = 2
    r = _run(_cfg(), sample)
    assert r["status"] == "ok", r["error"]
    assert r["timestamps"]["connect_attempts"] == 3
    assert r["timestamps"]["connect_backoff_s"] == pytest.approx(0.02)
    assert r["text"] == "first part second part"
    assert QUOTA_LEFT[0] == 0


def test_429_exhausted_is_a_retryable_connect_error(sample):
    QUOTA_LEFT[0] = 10
    r = _run(_cfg(), sample)
    assert r["status"] == "connect_error"
    assert r["http_status"] == 429
    assert len(r["evidence"]["connect_backoff"]) == 3
    assert r["timestamps"]["connect_attempts"] == 4
    assert "Maximum number of concurrent sessions" in r["error"]
    assert is_retryable(r["status"], r["http_status"])
    assert QUOTA_LEFT[0] == 6


def test_is_quota_error():
    assert is_quota_error(Exception("Failed to initialize Gladia session: 429 - {}"))
    assert is_quota_error(Exception("Maximum number of concurrent sessions reached"))
    assert not is_quota_error(Exception("Failed to initialize Gladia session: 401 - bad key"))
    assert not is_quota_error(Exception("session id 4291-ab"))


# --------------------------------------------------------- per-model close timeouts
def test_close_timeouts_per_model():
    assert close_timeout_s({}) == 2.0 and close_wait_s({}) == 5.0     # the old values
    g = load_model_config("gladia-solaria1-eu")
    assert g["service"].endswith("DrainingGladiaSTTService")
    assert g["drain_finals_on_close"] is True
    assert close_timeout_s(g) == 25.0 and close_wait_s(g) == 28.0
    assert close_timeout_s(g) > g["init"]["stop_wait_s"]
    others = [p for p in (ROOT / "configs/models").glob("*.yaml") if "gladia" not in p.name]
    assert others
    for p in others:
        m = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        assert "close_timeout_s" not in m and not m.get("drain_finals_on_close"), p.name
        assert close_wait_s(m) == 5.0


def test_other_streaming_vendor_session_is_unchanged(sample):
    """A model without the new keys: no close_* timestamps, no raw, same as before."""
    from asr_bench.adapters.mock_server import MockBehaviour, MockServer
    srv = MockServer(MockBehaviour(delay_s=0.05)).start()
    try:
        r = _run({"mode": "streaming", "adapter": "mock_stream", "url": srv.ws_url}, sample)
    finally:
        srv.stop()
    assert r["status"] == "ok"
    assert "close_start_ns" not in r["timestamps"] and r["raw"] is None
    assert "connect_attempts" not in r["timestamps"]
