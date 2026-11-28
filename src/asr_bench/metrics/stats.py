"""Statistics: paired, clustered bootstrap [D23], plus the ported simple-rate CI.

Paired: both models are scored on the same resampled sample IDs, and the
statistic is recomputed on each resample. "A beats B" comes from the CI of the
*difference*, never from whether two separate CIs overlap.
Clustered: when a cluster key is known (call_id, speaker_id) whole clusters are
resampled, because utterances from one call are not independent.
"""
from __future__ import annotations

import random
from typing import Callable, Hashable, Sequence

RESAMPLES = 1000
SEED = 12345


def bootstrap_ci(flags: list[bool], resamples: int = RESAMPLES, seed: int = SEED) -> tuple[float, float]:
    """Ported from dograh-experiments score.py@cd2ed09: percentile CI of a boolean mean."""
    if not flags:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(flags)
    means = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def _resample_ids(ids: Sequence[Hashable], clusters: dict | None, rng: random.Random) -> list:
    if not clusters:
        return [ids[rng.randrange(len(ids))] for _ in ids]
    groups: dict = {}
    for i in ids:
        groups.setdefault(clusters.get(i, i), []).append(i)
    keys = list(groups)
    out = []
    for _ in keys:
        out.extend(groups[keys[rng.randrange(len(keys))]])
    return out


def ci(ids: Sequence[Hashable], stat: Callable[[list], float | None],
       clusters: dict | None = None, resamples: int = RESAMPLES, seed: int = SEED,
       alpha: float = 0.05) -> tuple[float | None, float | None, float | None]:
    """(point, lo, hi) for any statistic of a list of sample IDs."""
    point = stat(list(ids))
    if point is None or not ids:
        return point, None, None
    rng = random.Random(seed)
    vals = [v for v in (stat(_resample_ids(ids, clusters, rng)) for _ in range(resamples))
            if v is not None]
    vals.sort()
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return point, lo, hi


def paired_diff(ids: Sequence[Hashable], stat_a: Callable[[list], float | None],
                stat_b: Callable[[list], float | None], clusters: dict | None = None,
                resamples: int = RESAMPLES, seed: int = SEED, alpha: float = 0.05) -> dict:
    """CI of stat_a - stat_b on identical resamples. Verdict from the CI alone."""
    ids = list(ids)
    a0, b0 = stat_a(ids), stat_b(ids)
    if a0 is None or b0 is None:
        return {"diff": None, "lo": None, "hi": None, "verdict": "insufficient data"}
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        rs = _resample_ids(ids, clusters, rng)
        a, b = stat_a(rs), stat_b(rs)
        if a is not None and b is not None:
            diffs.append(a - b)
    diffs.sort()
    lo = diffs[int(alpha / 2 * len(diffs))]
    hi = diffs[min(len(diffs) - 1, int((1 - alpha / 2) * len(diffs)))]
    verdict = ("A lower" if hi < 0 else "B lower" if lo > 0 else "not distinguishable")
    return {"diff": a0 - b0, "lo": lo, "hi": hi, "verdict": verdict, "n": len(ids)}
