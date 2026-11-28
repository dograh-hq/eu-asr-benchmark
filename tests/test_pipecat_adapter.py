"""The generic Pipecat STTService adapter: a fake service (no network, no SDK, no keys),
one real session through the mock server, and the vendor configs."""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import re
from pathlib import Path

import pytest
import yaml
from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.utils.time import time_now_iso8601

from asr_bench.adapters.base import AdapterError, build
from asr_bench.adapters.pipecat_service import PipecatServiceAdapter
from asr_bench.runner import ROOT, load_model_config, resolve_for_lang

SECRET = "sk-fake-secret-123456"


class FakeHTTPError(Exception):
    class _Resp:
        def __init__(self, status):
            self.status_code = status
            self.headers = {"x-request-id": "req-42", "content-type": "application/json"}

    def __init__(self, status: int):
        super().__init__(f"server rejected key {SECRET}")
        self.response = self._Resp(status)


class FakeSTT(STTService):
    """Emits a partial after 0.1 s of audio and, on VAD stop, an unconfirmed segment
    followed by the confirmed final (Deepgram-style request/confirm_finalize)."""

    def __init__(self, *, api_key=None, mode="ok", reply_delay_s=0.05, **kw):
        super().__init__(settings=STTSettings(model="fake", language=None),
                         ttfs_p99_latency=0.5, **kw)
        self.api_key = api_key
        self._mode, self._delay = mode, reply_delay_s
        self._session_id = "sess-123"
        self.bytes, self._partial, self._errored = 0, False, False

    async def setup(self, setup):
        await super().setup(setup)
        if self._mode == "setup_fail":
            raise FakeHTTPError(401)

    async def run_stt(self, audio: bytes):
        self.bytes += len(audio)
        if not self._partial and self.bytes >= 3200:
            self._partial = True
            yield InterimTranscriptionFrame("hel", "", time_now_iso8601())
        if self._mode == "error_mid" and self.bytes >= 6400 and not self._errored:
            self._errored = True
            await self.push_error("vendor said no", exception=FakeHTTPError(503))
        if self._mode == "natural" and self.bytes >= 6400 and not self._errored:
            self._errored = True
            yield TranscriptionFrame("natural final", "", time_now_iso8601(), finalized=True)
        yield None

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self.request_finalize()
            self.create_task(self._reply(), name="fake_reply")

    async def _reply(self):
        await asyncio.sleep(self._delay)
        await self.push_frame(TranscriptionFrame("early segment", "", time_now_iso8601()))
        self.confirm_finalize()
        await self.push_frame(TranscriptionFrame("hello world", "", time_now_iso8601()))


FAKE = f"{__name__}.FakeSTT"


def _cfg(**over):
    c = {"mode": "streaming", "adapter": "pipecat_service", "service": FAKE,
         "forced_endpoint": True, "timeouts": {"connect_s": 5}}
    c.update(over)
    return c


async def _drive(ad, n_chunks=20, finalize=True, settle_s=0.2):
    await ad.open(16000, {"sample_id": "s1"})
    for _ in range(n_chunks):
        await ad.send_audio(bytes(640))
        await asyncio.sleep(0)
    if finalize:
        await ad.finalize()
    await asyncio.sleep(settle_s)
    await ad.close()
    return [ev async for ev in ad.events()]


# ------------------------------------------------------------------- unit: fake service
async def test_build_registers_adapter():
    assert isinstance(build(_cfg()), PipecatServiceAdapter)


async def test_event_mapping_finalize_and_monotonic():
    ad = build(_cfg())
    assert ad.supports_forced_endpoint
    evs = await _drive(ad)
    kinds = [e.kind for e in evs]
    assert kinds == ["partial", "final", "final", "finalize_ack", "closed"], kinds
    assert [e.text for e in evs[:3]] == ["hel", "early segment", "hello world"]
    assert [e.from_finalize for e in evs[1:3]] == [False, True]   # only the confirmed final
    ts = [e.recv_ns for e in evs]
    assert ts == sorted(ts)


async def test_unforced_service_never_marks_from_finalize():
    ad = build(_cfg(forced_endpoint=False, init={"mode": "natural"}))
    assert not ad.supports_forced_endpoint
    evs = await _drive(ad, finalize=False)
    finals = [e for e in evs if e.kind == "final"]
    assert [e.text for e in finals] == ["natural final"]
    assert not finals[0].from_finalize and "finalize_ack" not in [e.kind for e in evs]


async def test_setup_failure_raises_adapter_error_with_evidence(monkeypatch):
    monkeypatch.setenv("FAKE_STT_KEY", SECRET)
    ad = build(_cfg(api_key_env="FAKE_STT_KEY", init={"mode": "setup_fail"}))
    with pytest.raises(AdapterError) as ei:
        await ad.open(16000, {})
    err = ei.value
    assert err.http_status == 401 and not err.retryable
    assert err.evidence["response_ids"] == {"x-request-id": "req-42"}
    assert err.evidence["vendor_ids"] == {"session_id": "sess-123"}
    assert SECRET not in str(err) and SECRET not in repr(err.evidence)
    await ad.close()


async def test_midstream_error_event_carries_evidence(monkeypatch):
    monkeypatch.setenv("FAKE_STT_KEY", SECRET)
    ad = build(_cfg(api_key_env="FAKE_STT_KEY", init={"mode": "error_mid"}))
    evs = await _drive(ad)
    errs = [e for e in evs if e.kind == "error"]
    assert len(errs) == 1
    raw = errs[0].raw
    assert raw["error"] == "vendor said no" and raw["http_status"] == 503
    assert raw["response_ids"]["x-request-id"] == "req-42"
    assert raw["vendor_ids"]["session_id"] == "sess-123"
    assert "[HTTP 503]" in errs[0].text and "req-42" in errs[0].text
    assert SECRET not in errs[0].text and SECRET not in repr(raw)


async def test_key_reaches_constructor_and_close_is_clean(monkeypatch):
    monkeypatch.setenv("FAKE_STT_KEY", SECRET)
    ad = build(_cfg(api_key_env="FAKE_STT_KEY"))
    evs = await _drive(ad)
    assert ad._svc.api_key == SECRET
    assert evs[-1].kind == "closed"
    assert list(ad._svc.task_manager.current_tasks()) == []
    left = [t for t in asyncio.all_tasks() if "FakeSTT" in t.get_name() and not t.done()]
    assert left == []
    await ad.close()                       # idempotent


async def test_direct_mode_same_events():
    evs = await _drive(build(_cfg(direct_mode=True)))
    assert [e.kind for e in evs] == ["partial", "final", "final", "finalize_ack", "closed"]


# ------------------------------------------------------------ end to end: real sessions
@pytest.fixture(scope="module")
def sample(mini_dataset):
    from asr_bench.datasets.audio import read_pcm16
    from asr_bench.datasets.manifest import read_manifest
    s = read_manifest(mini_dataset / "manifest.jsonl")[0]
    pcm, sr = read_pcm16(mini_dataset / s.audio["native"])
    return s, pcm, sr


def _spec(sample):
    from asr_bench.pipeline.session import SessionSpec
    s, pcm, sr = sample
    return SessionSpec(s.id, "native", pcm, sr, s.vad["native"].final_stop_s, s.reference,
                       drain_quiet_s=0.4)


def _run(cfg, spec):
    from asr_bench.pipeline import loop
    from asr_bench.pipeline.session import run_session
    return loop.run(run_session(cfg, spec))


def test_session_with_fake_service(sample):
    from asr_bench.metrics import latency as L
    r = _run(_cfg(init={"reply_delay_s": 0.1}), _spec(sample))
    m = L.compute("streaming", r["timestamps"], r["events"])
    assert r["status"] == "ok", r["error"]
    assert r["text"] == "early segment hello world"
    assert abs(m["from_finalize_ms"] - 100) < 15
    assert m["finalize_ack_ms"] is not None


def _mock_cfg(url):
    cfg = yaml.safe_load((ROOT / "configs/models/mock-pipecat.yaml").read_text(encoding="utf-8")
                         .replace("${MOCK_WS}", url))
    cfg["timeouts"] = {"connect_s": 5}
    return cfg


def test_session_through_mock_server(sample):
    from asr_bench.adapters.mock_server import MockBehaviour, MockServer
    from asr_bench.metrics import latency as L
    s = sample[0]
    srv = MockServer(MockBehaviour(delay_s=0.2)).start()
    try:
        r = _run(_mock_cfg(srv.ws_url), _spec(sample))
        m = L.compute("streaming", r["timestamps"], r["events"])
        assert r["status"] == "ok" and r["text"] == s.reference, r["error"]
        assert m["finalize_ack_ms"] is not None
        # Compare with the native adapter on the same server: on Windows the mock's own
        # sleep is quantised to ~15.6 ms, so the absolute error is not the Pipecat hop.
        rn = _run({"mode": "streaming", "adapter": "mock_stream", "url": srv.ws_url}, _spec(sample))
        mn = L.compute("streaming", rn["timestamps"], rn["events"])
        assert abs(m["from_finalize_ms"] - 200) < 25
        assert abs(m["from_finalize_ms"] - mn["from_finalize_ms"]) < 18
    finally:
        srv.stop()
    srv = MockServer(MockBehaviour(overrides={s.id: {"outcome": "429"}})).start()
    try:
        r = _run(_mock_cfg(srv.ws_url), _spec(sample))
        assert r["status"] == "vendor_error" and "mock error 429" in r["error"]
    finally:
        srv.stop()


# ------------------------------------------------------------------------- configs
NEW_CONFIGS = {   # config key -> (coverage-closed.md row prefix, required mode cell)
    "soniox-rt-v6-eu": ("Soniox STT", "S+B"),
    "speechmatics-enhanced-eu": ("Speechmatics", "S+B"),
    "elevenlabs-scribe-v2-rt": ("ElevenLabs Scribe v2", "S+B"),
    "gladia-solaria1-eu": ("Gladia Solaria-1", "S+B"),
    "azure-speech-eu": ("Azure Speech", "S+B"),
    "aws-transcribe-eu": ("Amazon Transcribe", "S"),
    "google-chirp3-eu": ("Google Cloud STT Chirp 3", "S+B"),
    "gemini-live-transcribe": ("Google Gemini Live", "S only"),
    "assemblyai-u36pro-rt-eu": ("AssemblyAI Universal-3.6 Pro Realtime", "S"),
    "deepgram-nova3-eu": ("Deepgram Nova-3", "S+B"),
}
COLS = ["de", "fr", "es", "it", "pt", "nl", "pl", "en", "cs", "da", "sv", "no", "fi", "ro", "hu", "el"]


def _coverage() -> dict[tuple[str, str], dict[str, str]]:
    rows = {}
    text = (ROOT / "docs/language-coverage.md").read_text(encoding="utf-8")
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 18 and cells[2][:1] in "YNP?":
            rows[(cells[0], cells[1])] = dict(zip(COLS, cells[2:]))
    return rows


def _row(prefix, mode):
    hits = [v for (name, m), v in _coverage().items() if name.startswith(prefix) and m == mode]
    assert len(hits) == 1, (prefix, mode, len(hits))
    return hits[0]


@pytest.mark.parametrize("key", sorted(NEW_CONFIGS))
def test_config_languages_come_from_coverage(key):
    m = load_model_config(key)
    row = _row(*NEW_CONFIGS[key])
    langs = m["languages"]
    for lang in langs:
        assert row[lang][:1] in "YP", f"{key}: {lang} is {row[lang]!r} in coverage-closed.md"
        r = resolve_for_lang(m, lang)
        assert r["lang"] == lang and "languages" not in r
        assert r["params"][m.get("language_param", "language")] == langs[lang]
    assert resolve_for_lang(m, "xx") is None
    assert m["mode"] == "streaming" and "region" in m and "price" in m
    assert "usd" in m["price"]


def test_no_yaml_boolean_language_codes():
    """YAML 1.1 reads an unquoted `no` as False: Norwegian would silently go N/A."""
    for p in sorted((ROOT / "configs/models").glob("*.yaml")):
        langs = yaml.safe_load(p.read_text(encoding="utf-8").replace("${MOCK_WS}", "x"))
        langs = (langs or {}).get("languages") or {}
        for k, v in langs.items():
            vals = v if isinstance(v, list) else [v]
            assert isinstance(k, str) and all(isinstance(x, str) for x in vals), (p.name, k, v)


def _service_file(path: str) -> Path:
    mod, _, _ = path.rpartition(".")
    if mod.startswith("asr_bench."):        # our own service subclasses (gladia_stt)
        return Path(importlib.util.find_spec(mod).origin)
    spec = importlib.util.find_spec("pipecat")
    return Path(spec.origin).parent.joinpath(*mod.split(".")[1:]).with_suffix(".py")


@pytest.mark.parametrize("key", sorted(k for k in NEW_CONFIGS if k != "deepgram-nova3-eu"))
def test_pipecat_config_is_well_formed(key, monkeypatch):
    m = load_model_config(key)
    assert m["adapter"] == "pipecat_service"
    assert isinstance(m["forced_endpoint"], bool)
    assert not re.search(r"(sk|key)[-_][A-Za-z0-9]{12,}", yaml.safe_dump(m))   # no literal keys
    f = _service_file(m["service"])
    cls = m["service"].rpartition(".")[2]
    assert f.exists() and f"class {cls}(" in f.read_text(encoding="utf-8")
    try:                                    # vendor SDK present: build Settings per language
        importlib.import_module(m["service"].rpartition(".")[0])
    except ImportError:
        pytest.skip(f"{key}: vendor SDK not installed; Settings not checked")
    for env in [m.get("api_key_env"), *(m.get("env_init") or {}).values()]:
        if env:
            monkeypatch.setenv(env, "dummy-not-a-key")
    for lang in m["languages"]:
        ad = PipecatServiceAdapter(resolve_for_lang(m, lang))
        assert ad._settings() is not None


SERVICE_LANG = {   # vendor value the service itself ends up with, for SDK-free services
    "soniox-rt-v6-eu": ("de", lambda s: [str(x) for x in s._settings.language_hints] == ["de"]),
    "assemblyai-u36pro-rt-eu": ("de", lambda s: [str(x) for x in s._settings.language_codes] == ["de"]),
    "elevenlabs-scribe-v2-rt": ("de", lambda s: s._settings.language == "deu"),
    "gladia-solaria1-eu": ("no", lambda s: s._settings.language_config.languages == ["no"]
                           and s._settings.language_config.code_switching is False),
}


@pytest.mark.parametrize("key", sorted(SERVICE_LANG))
async def test_language_reaches_the_service(key, monkeypatch):
    m = load_model_config(key)
    try:
        importlib.import_module(m["service"].rpartition(".")[0])
    except ImportError:
        pytest.skip("vendor SDK not installed")
    monkeypatch.setenv(m["api_key_env"], "dummy-not-a-key")
    lang, check = SERVICE_LANG[key]
    ad = PipecatServiceAdapter(resolve_for_lang(m, lang))
    svc = ad._cls(**ad._kwargs({"sample_id": "x"}))
    assert check(svc), svc._settings
    assert svc._settings.model == m["params"]["model"]
