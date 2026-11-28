"""Latency metrics computed from stored raw timestamps (never at run time).

Streaming
  ttfs_ms            last final segment - speech_end        Pipecat TTFS [D17], headline
  finalize_ack_ms    finalize ack (or from_finalize final) - speech_end   [D17]
  from_finalize_ms   last final - finalize_sent                (harness/vendor only)
  aa_ms              AA 2-second fallback, at selection_ns   [D18] (non-forced vendors)
Batch
  utterance_ms       response done - speech_end   (includes the stop_secs wait)
  ttfb_ms            first response byte - speech_end
Diagnostics
  vad_detect_lag_ms  final-stop detection time - its audio offset time
"""
from __future__ import annotations

import math

AA_WINDOW_S = 2.0


def _ms(a, b):
    return None if a is None or b is None else (a - b) / 1e6


def aa_fallback(events: list, speech_end_ns: int, window_s: float = AA_WINDOW_S):
    """Artificial Analysis rule, with the time the rule could decide [D18].

    1. first natural final within `window_s` of speech end -> selected at its arrival
    2. else first partial after the window                 -> selected at its arrival
    3. else latest partial before the window               -> selected at window end
    Returns (selection_ns, text, path) or (None, "", "none").
    """
    w = speech_end_ns + int(window_s * 1e9)
    finals = [e for e in events if e[0] == "final" and speech_end_ns <= e[2] <= w]
    if finals:
        e = min(finals, key=lambda x: x[2])
        return e[2], e[1], "natural_final"
    partials = [e for e in events if e[0] == "partial"]
    after = [e for e in partials if e[2] > w]
    if after:
        e = min(after, key=lambda x: x[2])
        return e[2], e[1], "partial_after_window"
    before = [e for e in partials if e[2] <= w]
    if before:
        e = max(before, key=lambda x: x[2])
        return w, e[1], "partial_before_window"
    return None, "", "none"


def compute(mode: str, ts: dict, events: list) -> dict:
    se = ts.get("speech_end_ns")
    m: dict = {"vad_detect_lag_ms": None}
    if ts.get("final_stop_detect_ns") and ts.get("stream_start_ns") is not None:
        anchor = ts["stream_start_ns"] + int(ts["final_stop_offset_s"] * 1e9)
        m["vad_detect_lag_ms"] = _ms(ts["final_stop_detect_ns"], anchor)
    if mode == "batch":
        m["utterance_ms"] = _ms(ts.get("done_ns"), se)
        m["ttfb_ms"] = _ms(ts.get("first_byte_ns"), se)
        m["request_ms"] = _ms(ts.get("done_ns"), ts.get("request_sent_ns"))
        m["headline_ms"] = m["utterance_ms"]
        return m
    finals = [e for e in events if e[0] == "final"]
    acks = [e for e in events if e[0] == "finalize_ack" or (e[0] == "final" and e[3])]
    ack_ns = min((e[2] for e in acks), default=None)
    last = max((e[2] for e in finals), default=None)
    m["ttfs_ms"] = _ms(last, se)
    m["first_final_ms"] = _ms(min((e[2] for e in finals), default=None), se)
    m["finalize_ack_ms"] = _ms(ack_ns, se)
    m["from_finalize_ms"] = _ms(last, ts.get("finalize_sent_ns"))
    m["finalize_to_ack_ms"] = _ms(ack_ns, ts.get("finalize_sent_ns"))
    m["post_ack_segments"] = sum(1 for e in finals if ack_ns and e[2] > ack_ns and not e[3])
    sel, _, path = aa_fallback(events, se) if se else (None, "", "none")
    m["aa_ms"], m["aa_path"] = _ms(sel, se), path
    m["headline_ms"] = m["ttfs_ms"]
    return m


def percentile(values: list[float], p: float) -> float | None:
    """Linear interpolation between closest ranks (numpy 'linear')."""
    v = sorted(x for x in values if x is not None and not math.isnan(x))
    if not v:
        return None
    k = (len(v) - 1) * p / 100.0
    f, c = math.floor(k), math.ceil(k)
    return v[f] if f == c else v[f] + (v[c] - v[f]) * (k - f)
