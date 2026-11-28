"""Failure attribution: rules on synthetic rows, interleaved schedule, and one end-to-end
mock run that injects (a) a vendor-only failure, (b) a simultaneous outage on every
model and the control vendor, (c) a clip that fails on every model."""
import json
import math
import sqlite3
import threading

import pytest

from asr_bench import attribution as A
from asr_bench import runner
from asr_bench.adapters.base import AdapterError
from asr_bench.adapters.mock_server import MockBehaviour, MockServer
from asr_bench.datasets.manifest import read_manifest
from asr_bench.load import netprobe
from asr_bench.metrics.wer import WerResult, utterance_wer
from asr_bench.pipeline import loop
from asr_bench.pipeline.session import exc_evidence, find_request_id
from asr_bench.report.aggregate import aggregate
from asr_bench.report.html import write_report
from asr_bench.report.verify import verify
from asr_bench.scoring import score_run

S = 1_000_000_000


def sess(cid, sample, t0, t1, status="ok", control=False, cond="native", attempt=0,
         http=None, error=None, ev=None, phase="sustain"):
    return A.Session(cid, cid, control, sample, cond, 1.0, 0, attempt, phase, status,
                     int(t0 * S), int(t1 * S), http, error, ev or {})


def neutral(t_from=0, t_to=400, step=5, ms=20.0, bad=()):
    """Neutral samples every `step` s; `bad` = {t: ms or None (failed)}."""
    out = []
    for t in range(t_from, t_to, step):
        if t in dict(bad):
            v = dict(bad)[t]
            out.append(A.NetPoint(t * S, "neutral", v, v is not None))
        else:
            out.append(A.NetPoint(t * S, "neutral", ms, True))
    return out


def label(attrs, s):
    return attrs[s.key].label


# ---------------------------------------------------------------- unit rules
def test_no_final_stop_is_harness():
    s = sess("A", "x", 100, 102, "no_final_stop")
    a = A.attribute([s, sess("B", "x", 110, 112)], neutral(), [])
    assert a[s.key].label == A.HARNESS and a[s.key].rule == "no_final_stop"


def test_vendor_error_with_healthy_control_and_neutral_is_vendor():
    f = sess("A", "x", 100, 102, "vendor_error", http=500, error="HTTP 500")
    rows = [f, sess("B", "x", 103, 105), sess("ctl", "y", 98, 101, control=True)]
    a = A.attribute(rows, neutral(), [])
    assert a[f.key].label == A.VENDOR and a[f.key].rule == "vendor_error_healthy"


def test_connect_error_message_is_vendor_when_healthy():
    f = sess("A", "x", 100, 100.2, "connect_error", error="ConnectionRefusedError: refused")
    a = A.attribute([f, sess("B", "x", 101, 103)], neutral(), [])
    assert a[f.key].label == A.VENDOR


def test_control_failure_in_window_is_harness():
    f = sess("A", "x", 100, 102, "vendor_error", http=500)
    c = sess("ctl", "y", 105, 107, "vendor_error", control=True)
    a = A.attribute([f, c, sess("B", "x", 150, 152)], neutral(), [])
    assert a[f.key].label == A.HARNESS and "control_failed" in a[f.key].rule
    assert a[c.key].label == A.HARNESS and a[c.key].rule == "control_failed"
    far = sess("A", "z", 300, 302, "vendor_error", http=500)        # control failure far away
    a = A.attribute([f, c, far, sess("B", "x", 150, 152)], neutral(), [])
    assert a[far.key].label == A.VENDOR


def test_neutral_degraded_or_failed_is_harness():
    f = sess("A", "x", 100, 102, "vendor_error", http=503)
    others = [sess("B", "x", 150, 152)]
    slow = A.attribute([f, *others], neutral(bad={100: 900.0}), [])
    assert slow[f.key].label == A.HARNESS and slow[f.key].rule == "neutral_degraded"
    down = A.attribute([f, *others], neutral(bad={105: None}), [])
    assert down[f.key].label == A.HARNESS
    mild = A.attribute([f, *others], neutral(bad={100: 50.0}), [])   # < median + 100 ms
    assert mild[f.key].label == A.VENDOR


def test_loop_lag_is_harness():
    f = sess("A", "x", 100, 102, "vendor_error", http=500)
    a = A.attribute([f, sess("B", "x", 150, 152)], neutral(), [(101 * S, 250.0)])
    assert a[f.key].label == A.HARNESS and a[f.key].rule == "loop_lag"
    a = A.attribute([f, sess("B", "x", 150, 152)], neutral(), [(101 * S, 20.0)])
    assert a[f.key].label == A.VENDOR


def test_bad_clip_needs_every_model_and_a_clean_failure_each():
    fa = sess("A", "x", 50, 52, "vendor_error", http=500)
    fb = sess("B", "x", 200, 202, "timeout")
    ok = [sess("A", "y", 60, 62), sess("B", "y", 210, 212)]
    a = A.attribute([fa, fb, *ok], neutral(), [])
    assert label(a, fa) == label(a, fb) == A.BAD_CLIP
    # B's only failure on x happened during an outage: no evidence the clip is bad
    c = sess("ctl", "q", 199, 203, "vendor_error", control=True)
    a = A.attribute([fa, fb, c, *ok], neutral(), [])
    assert label(a, fb) == A.HARNESS and label(a, fa) == A.VENDOR
    # a model succeeded on x once: not a bad clip
    a = A.attribute([fa, fb, sess("A", "x", 300, 302, attempt=1), *ok], neutral(), [])
    assert label(a, fa) == A.VENDOR


def test_timeout_needs_peers_answering():
    f = sess("A", "x", 100, 106, "timeout")
    a = A.attribute([f, sess("B", "y", 101, 103)], neutral(), [])
    assert a[f.key].label == A.VENDOR and a[f.key].rule == "timeout_peers_ok"
    a = A.attribute([f, sess("B", "y", 200, 203)], neutral(), [])
    assert a[f.key].label == A.UNKNOWN


def test_no_neutral_evidence_is_unknown():
    f = sess("A", "x", 100, 102, "vendor_error", http=500)
    a = A.attribute([f, sess("B", "x", 101, 103)], [], [])
    assert a[f.key].label == A.UNKNOWN and a[f.key].rule == "no_neutral_evidence"


def test_unknowns_concentrated_on_one_vendor_become_vendor():
    # A: 3 unexplained timeouts (no peers answering nearby); B: 1. A holds 75 % > 50 %.
    a_fail = [sess("A", f"a{i}", 1000 + 100 * i, 1006 + 100 * i, "timeout") for i in range(3)]
    b_fail = [sess("B", "b0", 2000, 2006, "timeout")]
    ok = [sess("A", f"ok{i}", 5000 + i, 5001 + i) for i in range(20)] +          [sess("B", f"ok{i}", 5000 + i, 5001 + i) for i in range(20)]
    a = A.attribute(a_fail + b_fail + ok, neutral(0, 6000), [])
    assert all(a[f.key].label == A.VENDOR and a[f.key].rule == "unknown_concentrated"
               for f in a_fail)
    assert a[b_fail[0].key].label == A.UNKNOWN          # B's single unknown stays unknown


def test_spread_or_few_unknowns_stay_unknown():
    # two unknowns each on A and B: no vendor holds more than half
    fails = [sess(m, f"{m}{i}", 1000 + 100 * i + (50 if m == "B" else 0),
                  1006 + 100 * i + (50 if m == "B" else 0), "timeout")
             for m in "AB" for i in range(2)]
    a = A.attribute(fails, neutral(0, 3000), [])
    assert all(a[f.key].label == A.UNKNOWN for f in fails)
    # only 2 unknowns, all on A: under SKEW_MIN_COUNT
    two = [sess("A", f"a{i}", 1000 + 100 * i, 1006 + 100 * i, "timeout") for i in range(2)]
    a = A.attribute(two + [sess("B", "ok", 5000, 5001)], neutral(0, 6000), [])
    assert all(a[f.key].label == A.UNKNOWN for f in two)


def test_summary_validity():
    ok = [sess("A", f"s{i}", 10 * i, 10 * i + 1) for i in range(30)]
    f = sess("A", "x", 500, 502, "vendor_error", http=500)
    rows = ok + [f, sess("ctl", "c", 1, 2, control=True)]
    a = A.attribute(rows, [], [])                    # no neutral -> unknown 1/31 > 1 %
    s = A.summarize(rows, a, control_configured=True)
    assert not s["valid"] and "unknown" in s["reasons"][0]
    a = A.attribute(rows, neutral(t_to=600), [])
    s = A.summarize(rows, a, control_configured=True)
    assert s["valid"] and s["by_label"][A.VENDOR] == 1 and s["control"]["fail_rate"] == 0
    rows2 = rows + [sess("ctl", "d", 800, 801, "timeout", control=True)]
    s = A.summarize(rows2, A.attribute(rows2, neutral(t_to=900), []), True)
    assert not s["valid"] and "control" in s["reasons"][0]


def test_penalized_wer_counts_vendor_and_drops_harness_for_all():
    def row(sid, status="ok", attempt=0):
        return {"sample_id": sid, "repeat": 0, "status": status, "attempt": attempt,
                "condition": "native", "level": 1.0}
    groups = {("A", "native", 1.0): [row("s1"), row("s2", "vendor_error"), row("s3", "timeout")],
              ("B", "native", 1.0): [row("s1"), row("s2"), row("s3")]}
    attrs = {("A", "s2", "native", 1.0, 0, 0): A.Attribution(A.VENDOR, "r"),
             ("A", "s3", "native", 1.0, 0, 0): A.Attribution(A.HARNESS, "r")}
    w = lambda e, n: WerResult(n, e, 0, 0, "", "")
    wer = {("A", "s1", "native", 1.0, 0): w(1, 10),
           ("B", "s1", "native", 1.0, 0): w(0, 10), ("B", "s2", "native", 1.0, 0): w(2, 8),
           ("B", "s3", "native", 1.0, 0): w(0, 5)}
    pen = A.penalize(groups, attrs, wer, lambda sid: {"s1": 10, "s2": 8, "s3": 5}[sid])
    pa, pb = pen[("A", "native", 1.0)], pen[("B", "native", 1.0)]
    assert pa["penalized_wer"] == round(9 / 18, 4) and pa["penalized"] == 1
    assert pb["penalized_wer"] == round(2 / 18, 4)              # s3 dropped for B too
    assert pa["dropped_all_models"] == pb["dropped_all_models"] == 1
    assert pa["kept"] == pb["kept"] == 2


def test_available_only_for_runs_recorded_with_attribution():
    assert not A.available(json.dumps({"name": "old", "models": []}))
    assert A.available(json.dumps({"name": "new", "network_probe": None}))
    assert not A.available(None)


def test_evidence_extraction():
    assert find_request_id({"metadata": {"request_id": "abc-123"}}) == "abc-123"
    assert find_request_id({"a": [{"b": 1}]}) is None
    ev = exc_evidence(AdapterError("HTTP 503: busy", http_status=503))
    assert ev["http_status"] == 503 and ev["exception_type"] == "AdapterError"

    class Close:
        code, reason = 1011, "internal error"

    class Closed(Exception):
        rcvd = Close()
    ev = exc_evidence(Closed("gone"))
    assert ev["ws_close_code"] == 1011 and ev["ws_close_reason"] == "internal error"


# ------------------------------------------------------------ interleaving
def _units(samples):
    return [({"key": "m1", "mode": "streaming"}, "native", samples),
            ({"key": "m2", "mode": "batch"}, "native", samples),
            ({"key": "m1", "mode": "streaming"}, "tel8k", samples)]


def test_closed_schedule_interleaves_units_and_spreads_control(mini_dataset):
    samples = read_manifest(mini_dataset / "manifest.jsonl")
    rc = runner.RunConfig(name="t", dataset=str(mini_dataset), models=["m1", "m2"],
                          control={"model": "mock-stream", "share": 0.2})
    jobs = runner.block_schedule(rc, _units(samples), samples, 1, 0, True)
    ranked = [j for j in jobs if j.unit != runner.CONTROL]
    assert len(ranked) == 3 * len(samples)
    for u in range(3):                                  # same samples for every unit
        assert sorted(j.sample.id for j in ranked if j.unit == u) == sorted(s.id for s in samples)
    for i in range(len(samples)):                       # one session per unit per round
        assert sorted(j.unit for j in ranked[3 * i:3 * i + 3]) == [0, 1, 2]
    ctrl = [i for i, j in enumerate(jobs) if j.unit == runner.CONTROL]
    assert len(ctrl) == math.ceil(0.2 * len(ranked)) and ctrl[0] > 0
    assert jobs == runner.block_schedule(rc, _units(samples), samples, 1, 0, True)     # seeded
    orders = {u: [j.sample.id for j in ranked if j.unit == u] for u in range(3)}
    assert len({tuple(o) for o in orders.values()}) > 1   # units do not share one order


def test_open_schedule_merges_units_on_one_timeline(mini_dataset):
    samples = read_manifest(mini_dataset / "manifest.jsonl")
    rc = runner.RunConfig(name="t", dataset=str(mini_dataset), models=["m1", "m2"],
                          load={"ramp_s": 0.1, "cool_s": 0.1},
                          control={"model": "mock-stream", "share": 0.1})
    jobs = runner.block_schedule(rc, _units(samples), samples, 4, 0, True)
    ts = [j.t_s for j in jobs]
    assert ts == sorted(ts)
    seq = [j.unit for j in jobs if j.unit != runner.CONTROL]
    blocks = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    assert blocks >= 3                                   # not unit-after-unit
    spans = {u: (min(j.t_s for j in jobs if j.unit == u), max(j.t_s for j in jobs if j.unit == u))
             for u in range(3)}
    assert all(spans[u][0] < spans[v][1] for u in spans for v in spans)   # windows overlap


def test_legacy_order_without_interleave(mini_dataset):
    samples = read_manifest(mini_dataset / "manifest.jsonl")
    rc = runner.RunConfig(name="t", dataset=str(mini_dataset), models=["m1"], interleave=False)
    jobs = runner.block_schedule(rc, _units(samples)[:1], samples, 1, 0, False)
    import random
    order = list(samples)
    random.Random(rc.load.seed).shuffle(order)
    assert [j.sample.id for j in jobs] == [s.id for s in order]


# -------------------------------------------------------------- end to end
def _pick_seed(rc, units, samples):
    """A seed whose schedule leaves two samples (a, c) fully outside the outage and its
    neighbours, so each injected fault has exactly one right label."""
    for seed in range(1, 1000):
        rc.load.seed = seed
        jobs = runner.block_schedule(rc, units, samples, 1, 0, True)
        b0 = next(i for i, j in enumerate(jobs) if j.unit == runner.CONTROL)
        b1 = b0 + 1
        while {0, 1} - {j.unit for j in jobs[b0 + 1:b1]}:
            b1 += 1
            if b1 > len(jobs):
                break
        if b1 > len(jobs):
            continue
        protected = set(range(b0 - 1, b1 + 1))
        clean = [s.id for s in samples
                 if all(i not in protected for i, j in enumerate(jobs)
                        if j.unit != runner.CONTROL and j.sample.id == s.id)]
        if len(clean) >= 2 and b0 >= 1:
            return seed, jobs, (b0, b1), clean[0], clean[1]
    raise AssertionError("no seed found")


@pytest.fixture(scope="module")
def e2e(mini_dataset, tmp_path_factory):
    samples = read_manifest(mini_dataset / "manifest.jsonl")
    texts = {s.id: s.reference for s in samples}
    db = tmp_path_factory.mktemp("attr") / "bench.sqlite"
    rc = runner.RunConfig(name="attr-e2e", dataset=str(mini_dataset),
                          models=["mock-stream", "mock-batch"], conditions=["native"],
                          levels=[1], drain_quiet_s=0.4, warmup=False, db=str(db),
                          control={"model": "mock-stream", "share": 0.3},
                          network_probe={"interval_s": 0.2, "timeout_s": 5.0,
                                         "neutral": None, "model_hosts": True})
    units = [({"key": "mock-stream"}, "native", samples), ({"key": "mock-batch"}, "native", samples)]
    seed, jobs, (b0, b1), a_id, c_id = _pick_seed(rc, units, samples)

    srv_a = MockServer(MockBehaviour(delay_s=0.05, overrides={c_id: {"outcome": "error"}}),
                       texts).start()                                   # model 1 + neutral
    srv_b = MockServer(MockBehaviour(delay_s=0.05, overrides={a_id: {"outcome": "error"},
                                                              c_id: {"outcome": "error"}}),
                       texts).start()                                   # model 2
    srv_c = MockServer(MockBehaviour(delay_s=0.05), texts).start()      # control
    rc.network_probe.neutral = srv_a.http_url
    p = runner.plan(rc, {"MOCK_WS": srv_a.ws_url, "MOCK_HTTP": srv_b.http_url},
                    {"MOCK_WS": srv_c.ws_url, "MOCK_HTTP": srv_c.http_url})
    outage = threading.Event()
    real_session, real_probe = runner.run_session, netprobe.probe
    calls = []

    async def session(cfg, spec, adapter=None):
        i = len(calls)
        on = b0 <= i < b1
        if on:                                   # everything fails, the network too
            outage.set()
            for s in (srv_a, srv_b, srv_c):
                s.b.fail_rate = 1.0
        try:
            r = await real_session(cfg, spec, adapter=adapter)
        finally:
            if on and i == b1 - 1:
                for s in (srv_a, srv_b, srv_c):
                    s.b.fail_rate = 0.0
                outage.clear()
        calls.append((cfg.get("role") or cfg["key"], spec.sample_id, on, r["status"]))
        return r

    async def probe(host, port, tls, timeout_s):
        if outage.is_set():
            return {"tcp_ms": None, "tls_ms": None, "ok": 0, "error": "injected outage"}
        return await real_probe(host, port, tls, timeout_s)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(runner, "run_session", session)
        mp.setattr(netprobe, "probe", probe)
        try:
            run_id = loop.run(runner.execute(p, progress=lambda *_: None))
        finally:
            for s in (srv_a, srv_b, srv_c):
                s.stop()
    sid = score_run(db, run_id, progress=lambda *_: None)
    return {"db": db, "run_id": run_id, "sid": sid, "calls": calls, "a": a_id, "c": c_id,
            "samples": {s.id: s for s in samples}, "jobs": jobs}


@pytest.fixture
def window(monkeypatch):
    # sessions run back to back at level 1: a 0.25 s window reaches only the neighbours
    monkeypatch.setattr(A, "WINDOW_S", 0.25)
    # This laptop (<1 GB free RAM) occasionally stalls a localhost connect or the loop past
    # 100 ms: a real harness signal, but not the injected one under test. Only failed
    # connects (the injected outage) and control failures count here; slow-connect and
    # loop-lag thresholds are covered by the synthetic unit tests above.
    monkeypatch.setattr(A, "NET_DEGRADED_ABS_MS", 10_000.0)
    monkeypatch.setattr(A, "LOOP_LAG_FLAG_MS", 10_000.0)


def _analysis(e2e):
    conn = sqlite3.connect(str(e2e["db"]))
    try:
        return A.analyze(conn, e2e["run_id"])
    finally:
        conn.close()


def test_e2e_labels(e2e, window):
    an = _analysis(e2e)
    attrs, sessions = an["attrs"], an["sessions"]
    calls = e2e["calls"]
    assert [c[3] for c in calls if c[2]] and all(c[3] != "ok" for c in calls if c[2])
    by = {(s.model, s.control, s.sample_id): s for s in sessions}
    # (a) vendor-only failure
    fa = by[("mock-batch", False, e2e["a"])]
    assert fa.status == "vendor_error" and attrs[fa.key].label == A.VENDOR, attrs[fa.key]
    assert by[("mock-stream", False, e2e["a"])].status == "ok"
    # (b) outage: every ranked failure inside it, and the control's, is harness_or_network
    inside = [(m, sid) for m, sid, on, _ in calls if on]
    assert {"control", "mock-stream", "mock-batch"} <= {m for m, _ in inside}
    for m, sid in inside:
        s = by[(("mock-stream" if m == "control" else m), m == "control", sid)]
        assert s.failed
        if sid != e2e["c"]:
            assert attrs[s.key].label == A.HARNESS, (m, sid, attrs[s.key])
    # (c) a clip that fails on every model
    for m in ("mock-stream", "mock-batch"):
        s = by[(m, False, e2e["c"])]
        assert s.failed and attrs[s.key].label == A.BAD_CLIP, attrs[s.key]
    summary = an["summary"]
    assert summary["by_label"][A.UNKNOWN] == 0
    assert not summary["valid"] and any("control" in r for r in summary["reasons"])
    assert summary["network"]["neutral_degraded"] > 0


def test_e2e_evidence_and_network_tables(e2e):
    conn = sqlite3.connect(str(e2e["db"]))
    ev = conn.execute("SELECT r.status, e.status, e.http_status, e.error_text, e.t_start_ns, "
                      "e.t_end_ns FROM results r JOIN session_evidence e USING "
                      "(run_id, config_id, sample_id, condition, level, repeat, attempt) "
                      "WHERE r.run_id=?", (e2e["run_id"],)).fetchall()
    n_failed = conn.execute("SELECT COUNT(*) FROM results WHERE run_id=? AND status!='ok'",
                            (e2e["run_id"],)).fetchone()[0]
    net = conn.execute("SELECT ok, error FROM net_samples WHERE run_id=?",
                       (e2e["run_id"],)).fetchall()
    conn.close()
    assert len(ev) == n_failed > 0
    assert all(a == b and t0 and t1 >= t0 for a, b, _, _, t0, t1 in ev)
    assert all(h == 500 for _, _, h, _, _, _ in ev)       # mock sends 500 on both paths
    assert any("HTTP 500" in (text or "") for _, _, _, text, _, _ in ev)   # batch error body
    assert any(ok for ok, _ in net) and any(e == "injected outage" for _, e in net)


def test_e2e_interleaved_in_time(e2e):
    an = _analysis(e2e)
    ranked = sorted((s for s in an["sessions"] if not s.control), key=lambda s: s.t0)
    span = {m: (min(s.t0 for s in ranked if s.model == m), max(s.t1 for s in ranked if s.model == m))
            for m in ("mock-stream", "mock-batch")}
    (a0, a1), (b0, b1) = span.values()
    assert a0 < b1 and b0 < a1                          # both models share one window
    seq = [s.model for s in ranked]
    assert sum(1 for x, y in zip(seq, seq[1:]) if x != y) >= 2
    ctrl = [s for s in an["sessions"] if s.control]
    assert ctrl and min(s.t0 for s in ctrl) > min(a0, b0) and max(s.t1 for s in ctrl) <= max(a1, b1) + 1


def test_e2e_penalized_wer_and_report(e2e, window, tmp_path):
    agg = aggregate(e2e["db"], e2e["run_id"], e2e["sid"], resamples=50)
    assert all(r["model"] != "control" for r in agg["rows"]) and len(agg["rows"]) == 2
    att = agg["attribution"]
    an = _analysis(e2e)
    dropped = {s.sample_id for s in an["sessions"] if s.failed and not s.control
               and an["attrs"][s.key].label in A.DROPPED}
    kept = [sid for sid in e2e["samples"] if sid not in dropped]
    assert e2e["a"] in kept
    ref = lambda sid: utterance_wer(e2e["samples"][sid].reference, "").ref_words
    rows = {r["model"]: r for r in agg["rows"]}
    assert rows["mock-batch"]["pooled_wer"] == 0.0          # failures hidden: looks perfect
    assert rows["mock-batch"]["penalized_wer"] == round(ref(e2e["a"]) / sum(map(ref, kept)), 4)
    assert rows["mock-stream"]["penalized_wer"] == 0.0
    m = {x["model"]: x for x in att["models"]}
    assert m["mock-batch"]["labels_all_attempts"][A.VENDOR] == 1
    assert m["mock-batch"]["kept"] == m["mock-stream"]["kept"] == len(kept)
    assert m["mock-batch"]["first_try_completion"] is not None
    out = write_report(e2e["db"], e2e["run_id"], e2e["sid"], tmp_path / "rep")
    html = out.read_text(encoding="utf-8")
    assert "Failures and who caused them" in html and "RUN INVALID" in html
    assert "penalized" in html.lower()
    assert verify(e2e["db"], e2e["run_id"], e2e["sid"], tmp_path / "rep") == []
    summary = A.write(e2e["db"], e2e["run_id"])
    conn = sqlite3.connect(str(e2e["db"]))
    n = conn.execute("SELECT COUNT(*) FROM failure_attribution WHERE run_id=?",
                     (e2e["run_id"],)).fetchone()[0]
    v = conn.execute("SELECT valid FROM run_attribution WHERE run_id=?",
                     (e2e["run_id"],)).fetchone()[0]
    conn.close()
    assert n == att["n_failures"] and v == int(summary["valid"]) == 0
