"""Integration: real pipeline against the local mock server."""
import pytest

from asr_bench.adapters.mock_server import MockBehaviour, MockServer
from asr_bench.datasets.audio import read_pcm16
from asr_bench.datasets.manifest import read_manifest
from asr_bench.metrics import latency as L
from asr_bench.pipeline import loop
from asr_bench.pipeline.session import SessionSpec, run_session


@pytest.fixture(scope="module")
def sample(mini_dataset):
    s = read_manifest(mini_dataset / "manifest.jsonl")[0]
    pcm, sr = read_pcm16(mini_dataset / s.audio["native"])
    return s, pcm, sr


def _spec(sample, cond="native"):
    s, pcm, sr = sample
    return SessionSpec(s.id, cond, pcm, sr, s.vad["native"].final_stop_s, s.reference,
                       drain_quiet_s=0.4)


def _run(cfg, spec):
    return loop.run(run_session(cfg, spec))


def test_forced_streaming_measures_mock_delay(sample):
    srv = MockServer(MockBehaviour(delay_s=0.2)).start()
    r = _run({"mode": "streaming", "adapter": "mock_stream", "url": srv.ws_url}, _spec(sample))
    m = L.compute("streaming", r["timestamps"], r["events"])
    assert r["status"] == "ok" and r["text"] == sample[0].reference
    assert abs(m["from_finalize_ms"] - 200) < 8           # loopback + scheduling
    assert m["finalize_ack_ms"] is not None
    srv.stop()


def test_two_segments_append(sample):
    s = sample[0]
    srv = MockServer(MockBehaviour(delay_s=0.05, segment_gap_s=0.1,
                                   overrides={s.id: {"segments": ["first part", "second part"]}})).start()
    r = _run({"mode": "streaming", "adapter": "mock_stream", "url": srv.ws_url}, _spec(sample))
    assert r["text"] == "first part second part"
    m = L.compute("streaming", r["timestamps"], r["events"])
    assert m["ttfs_ms"] - m["first_final_ms"] >= 90      # TTFS uses the LAST segment [D17]
    srv.stop()


def test_streaming_429_and_timeout(sample):
    s = sample[0]
    srv = MockServer(MockBehaviour(overrides={s.id: {"outcome": "429"}})).start()
    r = _run({"mode": "streaming", "adapter": "mock_stream", "url": srv.ws_url}, _spec(sample))
    assert r["status"] == "vendor_error"
    srv.stop()
    srv = MockServer(MockBehaviour(overrides={s.id: {"outcome": "timeout"}})).start()
    cfg = {"mode": "streaming", "adapter": "mock_stream", "url": srv.ws_url,
           "timeouts": {"final_after_speech_end_s": 1.0}}
    spec = _spec(sample)
    spec.max_drain_s = 2.0
    assert _run(cfg, spec)["status"] == "timeout"
    srv.stop()


def test_natural_endpoint_uses_aa_fallback(sample):
    srv = MockServer(MockBehaviour(delay_s=0.1, endpoint_delay_s=0.3)).start()
    r = _run({"mode": "streaming", "adapter": "mock_stream", "url": srv.ws_url,
              "forced_endpoint": False}, _spec(sample))
    m = L.compute("streaming", r["timestamps"], r["events"])
    assert r["status"] == "ok" and m["aa_path"] == "natural_final"
    assert "finalize_sent_ns" not in r["timestamps"]
    srv.stop()


def test_batch_ok_and_429(sample):
    s = sample[0]
    srv = MockServer(MockBehaviour(delay_s=0.1), {s.id: s.reference}).start()
    cfg = {"mode": "batch", "adapter": "openai_batch", "base_url": srv.http_url, "model": "m",
           "extra_headers": {"X-Mock-Sample": "{sample_id}"}}
    r = _run(cfg, _spec(sample))
    assert r["status"] == "ok" and r["text"] == s.reference
    srv.b.overrides = {s.id: {"outcome": "429"}}
    r = _run(cfg, _spec(sample))
    assert r["status"] == "vendor_error" and r["http_status"] == 429
    srv.stop()


def test_vad_offsets_do_not_depend_on_chunking(mini_dataset):
    from asr_bench.pipeline.vad import OffsetVad
    s = read_manifest(mini_dataset / "manifest.jsonl")[-1]
    pcm, sr = read_pcm16(mini_dataset / s.audio["native"])
    whole = [(e.kind, e.audio_offset_s) for e in OffsetVad(sr).feed(pcm)]
    v = OffsetVad(sr)
    chunked = []
    for i in range(0, len(pcm), 640):
        chunked += [(e.kind, e.audio_offset_s) for e in v.feed(pcm[i:i + 640])]
    assert whole == chunked and whole[-1][1] == s.vad["native"].final_stop_s


def test_pooled_analyzer_reuse_is_identical_to_fresh(mini_dataset):
    from asr_bench.pipeline import vad as V
    ss = read_manifest(mini_dataset / "manifest.jsonl")
    a, b = ss[-1], ss[0]
    pa, sr = read_pcm16(mini_dataset / a.audio["native"])
    pb, _ = read_pcm16(mini_dataset / b.audio["native"])
    fresh = [(e.kind, e.audio_offset_s) for e in V.OffsetVad(sr).feed(pa)]
    v = V.acquire(sr, 0.2)
    v.feed(pb)                       # dirty it with another stream
    V.release(v)                     # reset
    v2 = V.acquire(sr, 0.2)
    assert [(e.kind, e.audio_offset_s) for e in v2.feed(pa)] == fresh
    V.release(v2)
