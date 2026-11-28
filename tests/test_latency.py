from asr_bench.metrics import latency as L

MS = 1_000_000


def _ts(**kw):
    base = {"stream_start_ns": 0, "final_stop_offset_s": 3.0, "stop_secs": 0.2,
            "speech_end_ns": int(2.8e9), "final_stop_detect_ns": int(3.0e9) + 7 * MS,
            "finalize_sent_ns": int(3.0e9) + 8 * MS}
    base.update(kw)
    return base


def test_ttfs_is_last_segment_minus_speech_end():
    ev = [["partial", "hi", int(2.9e9), False],
          ["final", "hello", int(3.1e9), False],
          ["final", "world", int(3.3e9), True],
          ["finalize_ack", "", int(3.3e9), False]]
    m = L.compute("streaming", _ts(), ev)
    assert abs(m["ttfs_ms"] - 500) < 1e-6
    assert abs(m["finalize_ack_ms"] - 500) < 1e-6
    assert abs(m["first_final_ms"] - 300) < 1e-6
    assert abs(m["from_finalize_ms"] - 292) < 1e-6
    assert abs(m["vad_detect_lag_ms"] - 7) < 1e-6


def test_post_ack_segments_flagged():
    ev = [["final", "a", int(3.1e9), True], ["finalize_ack", "", int(3.1e9), False],
          ["final", "padding noise", int(3.6e9), False]]
    assert L.compute("streaming", _ts(), ev)["post_ack_segments"] == 1


def test_aa_fallback_paths_and_selection_time():
    se = int(2.8e9)
    assert L.aa_fallback([["final", "x", se + 500 * MS, False]], se) == (se + 500 * MS, "x", "natural_final")
    after = [["partial", "p1", se + 100 * MS, False], ["partial", "p2", se + 2500 * MS, False]]
    assert L.aa_fallback(after, se) == (se + 2500 * MS, "p2", "partial_after_window")
    before = [["partial", "p1", se + 100 * MS, False], ["partial", "p2", se + 900 * MS, False]]
    # [D18] decided at the window end, not when the partial arrived
    assert L.aa_fallback(before, se) == (se + 2000 * MS, "p2", "partial_before_window")
    assert L.aa_fallback([], se)[2] == "none"


def test_batch_utterance_latency():
    ts = _ts(request_sent_ns=int(3.0e9), first_byte_ns=int(3.3e9), done_ns=int(3.35e9))
    m = L.compute("batch", ts, [])
    assert abs(m["utterance_ms"] - 550) < 1e-6 and abs(m["request_ms"] - 350) < 1e-6


def test_percentile_linear():
    assert L.percentile([1, 2, 3, 4], 50) == 2.5
    assert L.percentile([5], 99) == 5
    assert L.percentile([], 50) is None
