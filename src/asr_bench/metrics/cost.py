"""Cost from each model's `price` config. Unknown price = None, never zero.

price:
  unit: per_minute | per_hour | per_1k_tokens | free
  usd: <number or null>
  billed_audio: sent | speech      # streaming vendors bill what you stream (silence too)
"""
from __future__ import annotations


def _per_min(m: dict) -> float | None:
    p = m.get("price") or {}
    unit, usd = p.get("unit"), p.get("usd")
    if unit == "free":
        return 0.0
    if usd is None:
        return None
    if unit == "per_minute":
        return float(usd)
    if unit == "per_hour":
        return float(usd) / 60.0
    return None


def billed_seconds(m: dict, final_stop_s: float, padded_s: float, drain_s: float) -> float:
    if m["mode"] == "batch":
        return final_stop_s
    return padded_s + drain_s


def session_cost(m: dict, r: dict, spec) -> float | None:
    rate = _per_min(m)
    if rate is None:
        return None
    ts = r.get("timestamps") or {}
    if m["mode"] == "batch":
        secs = spec.final_stop_s if r.get("status") == "ok" else 0.0
    else:
        start, end = ts.get("stream_start_ns"), ts.get("last_audio_sent_ns")
        secs = len(spec.pcm) / 2 / spec.sample_rate
        if start and end:
            secs = max(secs, (end - start) / 1e9)
    return rate * secs / 60.0


def estimate_cost(rc, samples, models) -> tuple[float | None, float]:
    """Projected USD (None if any price is unknown) and billed audio minutes."""
    total, minutes, unknown = 0.0, 0.0, False
    overrides = getattr(rc, "level_overrides", None) or {}
    for m in models:
        rate = _per_min(m)
        for cond in rc.conditions:
            secs, warm = 0.0, None
            for level in rc.levels:              # a level override may narrow conditions/samples
                if overrides and cond not in rc.level_conditions(level):
                    continue
                ss = samples
                if overrides and rc.level_per_lang(level):
                    from ..runner import level_samples
                    ss = level_samples(samples, rc.level_per_lang(level), rc.load.seed)
                if not ss:
                    continue
                lsecs = sum(billed_seconds(m, s.vad[cond].final_stop_s, s.duration_s + s.pad_s,
                                           rc.drain_quiet_s) for s in ss)
                secs += lsecs * rc.repeats
                if warm is None:
                    warm = lsecs / len(ss)
            if warm is None:
                continue
            secs += warm if rc.warmup else 0
            minutes += secs / 60.0
            if rate is None:
                unknown = True
            else:
                total += rate * secs / 60.0
    return (None if unknown else total), minutes
