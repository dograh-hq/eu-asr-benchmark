import random

from asr_bench.metrics.stats import _resample_ids, bootstrap_ci, ci, paired_diff


def _mean(src):
    return lambda s: sum(src[i] for i in s) / len(s)


def test_ported_bootstrap_ci_deterministic():
    flags = [True] * 30 + [False] * 70
    assert bootstrap_ci(flags) == bootstrap_ci(flags)
    lo, hi = bootstrap_ci(flags)
    assert lo < 0.3 < hi


def test_paired_diff_detects_consistent_gap():
    ids = list(range(200))
    r = paired_diff(ids, _mean({i: 0.10 for i in ids}), _mean({i: 0.20 for i in ids}), resamples=200)
    assert r["verdict"] == "A lower" and abs(r["diff"] + 0.10) < 1e-12


def test_paired_diff_noise_is_not_distinguishable():
    rng = random.Random(1)
    ids = list(range(100))
    a = {i: rng.random() for i in ids}
    b = {i: a[i] + rng.uniform(-0.05, 0.05) for i in ids}
    assert paired_diff(ids, _mean(a), _mean(b), resamples=300)["verdict"] == "not distinguishable"


def test_paired_beats_overlap_on_correlated_data():
    # Two models with large per-sample variance but a consistent 1-point gap:
    # separate CIs overlap, the paired difference CI excludes zero.
    rng = random.Random(2)
    ids = list(range(300))
    base = {i: rng.uniform(0, 0.5) for i in ids}
    a = {i: base[i] for i in ids}
    b = {i: base[i] + 0.01 for i in ids}
    _, alo, ahi = ci(ids, _mean(a), resamples=300)
    _, blo, bhi = ci(ids, _mean(b), resamples=300)
    assert alo < bhi and blo < ahi            # overlap
    assert paired_diff(ids, _mean(a), _mean(b), resamples=300)["verdict"] == "A lower"


def test_clustered_resample_keeps_whole_clusters():
    ids = ["a1", "a2", "b1", "b2", "c1"]
    clusters = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "c1": "C"}
    for seed in range(20):
        rs = _resample_ids(ids, clusters, random.Random(seed))
        for c in ("A", "B"):
            assert len([i for i in rs if clusters[i] == c]) % 2 == 0


def test_ci_point_is_full_sample():
    p, lo, hi = ci([1, 2, 3, 4], lambda s: sum(s) / len(s), resamples=100)
    assert p == 2.5 and lo <= p <= hi
