"""parallel_models: level 1 runs each model's closed loop side by side.

Fake models and a fake run_session (no network, no VAD workers, no paid calls). Checks:
each model has exactly one call in flight, models overlap in time, each model keeps the
serial run's seeded order, the shared cost cap stops every model with overshoot of at most
one in-flight call per model, and a slow or crashing model does not block the others."""
import asyncio
import json
import math
import sqlite3
from pathlib import Path

import pytest

from asr_bench import runner
from asr_bench.clock import now_ns
from asr_bench.datasets.manifest import read_manifest
from asr_bench.pipeline import loop, vad_pool

ROOT = Path(__file__).resolve().parents[1]
PRICE = 1.0          # USD per minute: one mini clip (~2-4 s) costs about $0.03-0.07


def _cfg(key, subst=None):
    m = {"key": key, "mode": "streaming", "adapter": "mock_stream",
         "price": {"unit": "per_minute", "usd": PRICE},
         "timeouts": {"connect_s": 10.0, "final_after_speech_end_s": 5.0, "batch_request_s": 30.0}}
    if key == "ctl":
        m.update(hosting="local-mock", price={"unit": "free"})
    return m


class Fake:
    """Stands in for run_session: records every call with its interval and in-flight counts."""

    def __init__(self, delay_s=0.03, slow=None, boom=None):
        self.delay_s, self.slow, self.boom = delay_s, slow or {}, boom or {}
        self.calls: list[dict] = []
        self.inflight: dict[str, int] = {}
        self.max_inflight: dict[str, int] = {}
        self.total, self.max_total = 0, 0

    async def __call__(self, cfg, spec, adapter=None):
        key = "control" if cfg.get("role") == "control" else cfg["key"]
        n_before = sum(1 for c in self.calls if c["model"] == key)
        seq = self.seq = getattr(self, "seq", 0) + 1
        if key in self.boom and n_before == self.boom[key]:
            raise RuntimeError("injected harness bug")
        self.inflight[key] = self.inflight.get(key, 0) + 1
        self.max_inflight[key] = max(self.max_inflight.get(key, 0), self.inflight[key])
        self.total += 1
        self.max_total = max(self.max_total, self.total)
        t0 = now_ns()
        try:
            await asyncio.sleep(self.slow.get(key, self.delay_s))
        finally:
            self.inflight[key] -= 1
            self.total -= 1
        t1 = now_ns()
        self.calls.append({"model": key, "seq": seq, "sample": spec.sample_id, "cond": spec.condition,
                           "t0": t0, "t1": t1})
        return {"status": "ok", "error": None, "http_status": None, "text": spec.reference,
                "timestamps": {"session_start_ns": t0, "session_end_ns": t1},
                "events": [], "raw": None, "vad": [], "evidence": {}}


@pytest.fixture
def run(mini_dataset, tmp_path, monkeypatch):
    """run(fake, **run-config overrides) -> (plan, run_id, validity, db)."""
    monkeypatch.setattr(runner, "load_model_config", _cfg)
    warm_seen = []
    monkeypatch.setattr(vad_pool, "start", lambda workers=None, warm=(): warm_seen.append(list(warm)))
    monkeypatch.setattr(vad_pool, "stop", lambda: None)

    def go(fake, **kw):
        monkeypatch.setattr(runner, "run_session", fake)
        args = dict(name="par", dataset=str(mini_dataset), models=["m-a", "m-b", "m-c"],
                    conditions=["native", "tel8k"], levels=[1], warmup=False,
                    db=str(tmp_path / f"bench-{len(warm_seen)}.sqlite"), network_probe=None,
                    parallel_models=True)
        args.update(kw)
        rc = runner.RunConfig(**args)
        p = runner.plan(rc)
        run_id = loop.run(runner.execute(p, progress=lambda *_: None))
        conn = sqlite3.connect(rc.db)
        row = conn.execute("SELECT validity, status FROM runs WHERE run_id=?", (run_id,)).fetchone()
        conn.close()
        assert row[1] == "done"
        return p, run_id, json.loads(row[0]), rc.db
    go.warm_seen = warm_seen
    return go


def _ranked(fake):
    return [c for c in fake.calls if c["model"] != "control"]


def test_default_off_and_on_in_eu_full():
    rc = runner.RunConfig(name="x", dataset="d", models=["m"])
    assert rc.parallel_models is False
    eu = runner.RunConfig.load_file(ROOT / "configs" / "runs" / "eu-full.yaml")
    assert eu.parallel_models is True and eu.levels == [1, 8]


def test_one_call_per_model_and_models_overlap(run):
    fake = Fake()
    p, _, v, db = run(fake)
    n = 3 * 2 * len(p.samples)
    assert len(fake.calls) == n
    assert fake.max_inflight == {"m-a": 1, "m-b": 1, "m-c": 1}      # level 1 per model
    assert fake.max_total == 3                                        # the models run side by side
    span = {k: (min(c["t0"] for c in fake.calls if c["model"] == k),
                max(c["t1"] for c in fake.calls if c["model"] == k)) for k in ("m-a", "m-b", "m-c")}
    assert all(span[a][0] < span[b][1] for a in span for b in span)   # every pair overlaps
    lv = v["levels"][0]
    assert lv["model"] == "parallel 3 models x6" and lv["completed"] == n and lv["rows_ok"]
    assert lv["concurrency"] == 3 and v["parallel_models"] is True
    assert {k: x["sessions"] for k, x in lv["models"].items()} == {"m-a": 8, "m-b": 8, "m-c": 8}
    assert v["valid"] == lv["valid"] and "loop_lag_p99_ms" in lv      # loop lag still measured
    n_rows = sqlite3.connect(db).execute("SELECT COUNT(*) FROM results").fetchone()[0]
    assert n_rows == n


def test_each_model_keeps_the_serial_order(run):
    par, ser = Fake(), Fake()
    run(par)
    run(ser, parallel_models=False)
    assert ser.max_total == 1                                         # serial: one at a time
    for k in ("m-a", "m-b", "m-c"):
        order = lambda f: [(c["sample"], c["cond"]) for c in f.calls if c["model"] == k]
        assert order(par) == order(ser)


def test_warmups_per_model_then_sustain(run):
    fake = Fake()
    p, run_id, v, db = run(fake, warmup=True)
    conn = sqlite3.connect(db)
    phases = dict(conn.execute("SELECT phase, COUNT(*) FROM results GROUP BY phase").fetchall())
    assert phases == {"warmup": 6, "sustain": 3 * 2 * len(p.samples)}   # one per lane
    assert fake.max_inflight == {"m-a": 1, "m-b": 1, "m-c": 1}
    assert {k: x["warmups"] for k, x in v["levels"][0]["models"].items()} == \
        {"m-a": 2, "m-b": 2, "m-c": 2}


def test_cost_cap_stops_every_model(run):
    fake = Fake()
    cap = 0.2
    p, _, v, db = run(fake, max_usd=cap)
    assert v["budget_stop"] is True
    n = 3 * 2 * len(p.samples)
    assert 0 < len(fake.calls) < n
    conn = sqlite3.connect(db)
    costs = [r[0] for r in conn.execute("SELECT cost_usd FROM results")]
    assert abs(sum(costs) - v["spent_usd"]) < 1e-9
    # every model checks the shared cap before it starts a call, so at most one call per
    # model can still be in flight when the cap is crossed
    assert v["spent_usd"] <= cap + 3 * max(costs) + 1e-9
    assert all(x["budget_stop"] for x in v["levels"][0]["models"].values())


def test_slow_model_does_not_block_the_others(run):
    fake = Fake(slow={"m-c": 0.3})
    p, _, v, _ = run(fake, conditions=["native"])
    per = len(p.samples)
    done = {k: max(c["t1"] for c in fake.calls if c["model"] == k) for k in ("m-a", "m-b")}
    slow = sorted(c["t1"] for c in fake.calls if c["model"] == "m-c")
    assert len(slow) == per
    assert max(done.values()) < slow[1]          # fast models finished before m-c's 2nd call
    assert v["valid"] == v["levels"][0]["valid"]


def test_crashing_model_stops_alone_and_marks_run_invalid(run):
    fake = Fake(boom={"m-b": 1})                 # m-b raises on its 2nd session
    p, _, v, _ = run(fake)
    n_each = 2 * len(p.samples)
    got = {k: sum(1 for c in fake.calls if c["model"] == k) for k in ("m-a", "m-b", "m-c")}
    assert got == {"m-a": n_each, "m-b": 1, "m-c": n_each}
    lv = v["levels"][0]
    assert set(lv["crashed"]) == {"m-b"} and "injected harness bug" in lv["crashed"]["m-b"]
    assert lv["valid"] is False and v["valid"] is False


def test_control_keeps_its_place_and_runs_alone(run):
    fake = Fake()
    p, _, v, _ = run(fake, control={"model": "ctl", "share": 0.25})
    ranked = _ranked(fake)
    ctrl = [c for c in fake.calls if c["model"] == "control"]
    assert len(ctrl) == math.ceil(0.25 * len(ranked))
    assert fake.max_inflight["control"] == 1 and fake.max_total <= 4
    first, last = min(c["t0"] for c in ranked), max(c["t1"] for c in ranked)
    assert all(first < c["t0"] < last for c in ctrl)          # spread through the block
    assert v["levels"][0]["models"]["control"]["sessions"] == len(ctrl)


def test_concurrency_and_vad_warm_for_eu_full_shape(mini_dataset):
    """11 models x 6 languages x 2 conditions; level 8 phone line only (eu-full)."""
    samples = read_manifest(mini_dataset / "manifest.jsonl")
    rc = runner.RunConfig(name="x", dataset="d", models=[], conditions=["native", "tel8k"],
                          levels=[1, 8], level_overrides={8: {"conditions": ["tel8k"]}},
                          parallel_models=True)
    lanes = [({"key": f"m{i}", "lang": lang}, c, samples)
             for i in range(11) for lang in "de fr en it es nl".split() for c in rc.conditions]
    assert runner.level_concurrency(rc, lanes, 1) == 11
    assert runner.level_concurrency(rc, lanes, 8) == 88          # 8 per model, not 8 per lane
    assert runner.vad_warm(rc, lanes, samples) == [(8000, 0.2, 88 + 5), (16000, 0.2, 11 + 5)]
    serial = rc.model_copy(update={"parallel_models": False})     # flag off: unchanged
    assert runner.level_concurrency(serial, lanes, 1) == 1
    assert runner.level_concurrency(serial, lanes, 8) == 8 * 66


# ------------------------------------------------------------- level N > 1: N per model
def test_level_8_is_8_per_model_side_by_side(run):
    fake = Fake(delay_s=0.1)
    p, _, v, db = run(fake, levels=[8])
    n_each = 2 * len(p.samples)                                   # 8 jobs per model
    assert {k: sum(1 for c in fake.calls if c["model"] == k) for k in ("m-a", "m-b", "m-c")} == \
        {"m-a": n_each, "m-b": n_each, "m-c": n_each}
    assert all(fake.max_inflight[k] <= 8 for k in ("m-a", "m-b", "m-c"))
    assert fake.max_total == 3 * 8                                # models x N, all at once
    span = {k: (min(c["t0"] for c in fake.calls if c["model"] == k),
                max(c["t1"] for c in fake.calls if c["model"] == k)) for k in ("m-a", "m-b", "m-c")}
    assert all(span[a][0] < span[b][1] for a in span for b in span)
    lv = v["levels"][0]
    assert lv["concurrency"] == 24 and lv["level"] == 8 and lv["rows_ok"]
    assert "loop_lag_p99_ms" in lv and v["valid"] == lv["valid"]


def test_level_n_caps_each_model_and_keeps_order(run):
    fake, ser = Fake(delay_s=0.05), Fake()
    p, _, v, db = run(fake, levels=[3])
    run(ser, parallel_models=False)                               # level-1 serial order
    assert fake.max_inflight == {"m-a": 3, "m-b": 3, "m-c": 3}    # never more than N
    assert fake.max_total == 9
    for k in ("m-a", "m-b", "m-c"):                               # workers take jobs in order
        started = sorted((c for c in fake.calls if c["model"] == k), key=lambda c: c["seq"])
        order = lambda cs: [(c["sample"], c["cond"]) for c in cs]
        assert order(started) == order([c for c in ser.calls if c["model"] == k])
    phases = sqlite3.connect(db).execute(
        "SELECT phase, COUNT(*) FROM results GROUP BY phase").fetchall()
    assert dict(phases) == {"ramp": 9, "sustain": 6, "cooldown": 9}   # first/last 3 per model


def test_level_n_cost_cap_stops_every_model(run):
    fake = Fake(delay_s=0.05)
    cap = 0.3
    p, _, v, db = run(fake, levels=[3], max_usd=cap)
    assert v["budget_stop"] is True and len(fake.calls) < 3 * 2 * len(p.samples)
    costs = [r[0] for r in sqlite3.connect(db).execute("SELECT cost_usd FROM results")]
    assert v["spent_usd"] <= cap + 3 * 3 * max(costs) + 1e-9     # at most N in flight per model
    assert all(x["budget_stop"] for x in v["levels"][0]["models"].values())


def test_level_n_crash_stops_only_that_model(run):
    fake = Fake(boom={"m-b": 2})
    p, _, v, _ = run(fake, levels=[3])
    n_each = 2 * len(p.samples)
    got = {k: sum(1 for c in fake.calls if c["model"] == k) for k in ("m-a", "m-b", "m-c")}
    assert got["m-a"] == got["m-c"] == n_each and got["m-b"] < n_each
    assert set(v["levels"][0]["crashed"]) == {"m-b"} and v["valid"] is False
