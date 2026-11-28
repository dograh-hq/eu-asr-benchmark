"""Retry the failed sessions of a finished run, as new attempts in the same run.

    results (latest attempt per key) ──► retryable failures ──► project cost ──► gate
        ──► per model x condition: warm-up, then one session at a time (closed loop)
        ──► rows with attempt = previous + 1 ──► runs.validity["retries"]

Why attempts and not a new run: completion on the FIRST try is a reliability
finding (a vendor outage is real), while accuracy and latency should not be
judged on calls that never got an answer. Keeping both in one run lets the
report show first-try completion beside final completion, on the same samples.

Rules
  retryable   timeout, connect_error, disconnected, vendor_stall (the vendor never
              closed the session, transcript possibly truncated); vendor_error only when the HTTP
              status is unknown, 408, 429 or 5xx (a 400 would fail again)
  never       no_final_stop (harness/VAD, not the vendor); ok
  config      the stored resolved config (model_configs), not today's YAML, so a
              retry uses exactly the settings of the original attempt
  latency     a retry runs alone, not under the original load: at level 1 it
              keeps phase=sustain (same conditions); above level 1 it is stored
              with phase=retry, which the latency cohort excludes
  control     control-vendor sessions are never retried
  evidence    failed retries get session_evidence rows; for runs recorded with
              attribution the NetSampler runs during the retry too, so a retry's
              failure can be attributed like any other
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .adapters.base import build
from .datasets.audio import read_pcm16
from .datasets.manifest import Sample
from .load.sysmon import SysMon
from .metrics.cost import _per_min, billed_seconds, session_cost
from .pipeline.session import SessionSpec, run_session
from .attribution import available
from .load.netprobe import NetSampler
from .runner import RunConfig, endpoint_url, evidence_row, plan
from .storage import Store, canonical_json, gz

RETRYABLE = ("timeout", "connect_error", "disconnected", "vendor_error", "vendor_stall")


def is_retryable(status: str, http_status: int | None) -> bool:
    if status not in RETRYABLE:
        return False
    if status == "vendor_error":
        return http_status is None or http_status in (408, 429) or http_status >= 500
    return True


@dataclass
class RetryItem:
    config_id: str
    sample_id: str
    condition: str
    level: float
    repeat: int
    prev_attempt: int
    status: str


@dataclass
class RetryPlan:
    db: Path
    run_id: str
    rc: RunConfig
    samples: dict[str, Sample]
    dataset_dir: Path
    models: dict[str, dict]          # config_id -> resolved config (endpoint swapped for mocks)
    items: list[RetryItem]
    projected_usd: float | None
    audio_minutes: float
    spent_usd: float
    validity: dict
    probe: bool = False              # run recorded with attribution: sample the network too


def failed_items(conn: sqlite3.Connection, run_id: str) -> list[RetryItem]:
    rows = conn.execute("""
        SELECT config_id, sample_id, condition, level, repeat, attempt, status, http_status
        FROM results r WHERE run_id=? AND phase!='warmup'
          AND attempt = (SELECT MAX(x.attempt) FROM results x
                         WHERE x.run_id=r.run_id AND x.config_id=r.config_id
                           AND x.sample_id=r.sample_id AND x.condition=r.condition
                           AND x.level=r.level AND x.repeat=r.repeat AND x.phase!='warmup')
        ORDER BY config_id, condition, level, repeat, sample_id""", (run_id,)).fetchall()
    return [RetryItem(r[0], r[1], r[2], r[3], r[4], r[5], r[6])
            for r in rows if is_retryable(r[6], r[7])]


def _swap_mock_endpoint(cfg: dict, subst: dict | None) -> dict:
    """A local mock listens on a new port each time; point stored configs at the live one."""
    if not subst or cfg.get("hosting") != "local-mock":
        return cfg
    cfg = dict(cfg)
    if "url" in cfg and "MOCK_WS" in subst:
        cfg["url"] = subst["MOCK_WS"]
    if "base_url" in cfg and "MOCK_HTTP" in subst:
        cfg["base_url"] = subst["MOCK_HTTP"]
    return cfg


def plan_retry(db: Path, run_id: str, subst: dict | None = None,
               exclude: list[str] | None = None) -> RetryPlan:
    """exclude: model keys, each optionally @level, whose failures are not retried, e.g.
    sessions a later run already replaced (same format as `score --exclude`)."""
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    run = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if run is None:
        raise SystemExit(f"run {run_id} not found in {db}")
    if run["status"] != "done":
        raise SystemExit(f"run {run_id} is '{run['status']}', not done; retry only finished runs")
    rc = RunConfig.model_validate(json.loads(run["run_config"]))
    items = failed_items(conn, run_id)
    models = {r["config_id"]: _swap_mock_endpoint(json.loads(r["config"]), subst)
              for r in conn.execute("SELECT * FROM model_configs WHERE config_id IN "
                                    "(SELECT DISTINCT config_id FROM results WHERE run_id=?)",
                                    (run_id,))}
    validity = json.loads(run["validity"] or "{}")
    conn.close()
    # the control vendor is a harness probe, never retried
    items = [i for i in items if models[i.config_id].get("role") != "control"]
    if exclude:
        from .scoring import _excluded
        items = [i for i in items if not _excluded(
            {"model_key": models[i.config_id]["key"], "level": i.level}, exclude)]
    p = plan(rc, subst)
    if p.dataset_hash != run["dataset_hash"]:
        raise SystemExit("dataset on disk differs from the one this run used (hash mismatch)")
    samples = {s.id: s for s in p.samples}
    usd, secs, unknown = 0.0, 0.0, False
    groups = {(i.config_id, i.condition) for i in items}
    for i in items:
        m, s = models[i.config_id], samples[i.sample_id]
        b = billed_seconds(m, s.vad[i.condition].final_stop_s, s.duration_s + s.pad_s,
                           rc.drain_quiet_s)
        secs += b
        rate = _per_min(m)
        if rate is None:
            unknown = True
        else:
            usd += rate * b / 60.0
    for cid, cond in groups:                     # one warm-up per model x condition
        m = models[cid]
        s = samples[next(i.sample_id for i in items if (i.config_id, i.condition) == (cid, cond))]
        b = billed_seconds(m, s.vad[cond].final_stop_s, s.duration_s + s.pad_s, rc.drain_quiet_s)
        secs += b
        rate = _per_min(m)
        usd += 0.0 if rate is None else rate * b / 60.0
    return RetryPlan(Path(db), run_id, rc, samples, p.dataset_dir, models, items,
                     None if unknown else usd, secs / 60.0, validity.get("spent_usd", 0.0) or 0.0,
                     validity, available(run["run_config"]))


async def execute_retry(rp: RetryPlan, progress=print) -> dict:
    rc = rp.rc
    store = Store(rp.db)
    from .pipeline import vad_pool
    rates = {rp.samples[i.sample_id].sample_rate[i.condition] for i in rp.items}
    await asyncio.to_thread(vad_pool.start, None, [(sr, rc.stop_secs, 4) for sr in rates])
    spent = rp.spent_usd
    summary = {"utc": datetime.now(timezone.utc).isoformat(), "groups": [], "budget_stop": False}
    sampler = None
    if rp.probe and rc.network_probe is not None:
        targets = [("neutral", rc.network_probe.neutral)] if rc.network_probe.neutral else []
        if rc.network_probe.model_hosts:
            targets += [(m["key"], endpoint_url(m)) for m in rp.models.values()
                        if m.get("role") != "control" and endpoint_url(m)]
        sampler = NetSampler(store, rp.run_id, targets, rc.network_probe.interval_s,
                             rc.network_probe.timeout_s).start()
    by_group: dict[tuple, list[RetryItem]] = {}
    for i in rp.items:
        by_group.setdefault((i.config_id, i.condition), []).append(i)
    try:
        for (cid, cond), items in by_group.items():
            m = rp.models[cid]
            shared = build(m) if m["mode"] == "batch" else None
            mon = SysMon(store, rp.run_id)
            mon.level, mon.phase = 1, "retry"
            mon.start()
            recovered, attempted, cost_g = 0, 0, 0.0
            attempt_no = max(i.prev_attempt for i in items) + 1

            async def session(s: Sample):
                pcm, sr = read_pcm16(rp.dataset_dir / s.audio[cond])
                spec = SessionSpec(s.id, cond, pcm, sr, s.vad[cond].final_stop_s, s.reference,
                                   rc.stop_secs, rc.chunk_ms, rc.drain_quiet_s)
                mon.active += 1
                try:
                    r = await run_session(m, spec, adapter=shared)
                finally:
                    mon.active -= 1
                return r, session_cost(m, r, spec)

            if rc.warmup:
                w = rp.samples[items[0].sample_id]
                r, c = await session(w)
                spent += c or 0.0
                cost_g += c or 0.0
                store.put("results", _row(rp.run_id, cid, w.id, cond, items[0].level, -1,
                                          attempt_no, "warmup", r, c))
            for it in items:
                if rc.max_usd and spent > rc.max_usd:
                    summary["budget_stop"] = True
                    break
                r, c = await session(rp.samples[it.sample_id])
                spent += c or 0.0
                cost_g += c or 0.0
                attempted += 1
                recovered += r["status"] == "ok"
                phase = "sustain" if it.level <= 1 else "retry"
                store.put("results", _row(rp.run_id, cid, it.sample_id, cond, it.level, it.repeat,
                                          it.prev_attempt + 1, phase, r, c))
                if r["status"] != "ok":
                    store.put("session_evidence", evidence_row(
                        rp.run_id, cid, it.sample_id, cond, it.level, it.repeat,
                        it.prev_attempt + 1, r))
            await store.flush()
            v = await mon.stop()
            v.update(model=m["key"], condition=cond, attempt=attempt_no, retried=attempted,
                     recovered=recovered, cost_usd=cost_g)
            summary["groups"].append(v)
            progress(f"  {m['key']:<32} {cond:<6} retried {attempted}, recovered {recovered}, "
                     f"loop-lag P99 {v['loop_lag_p99_ms']:.2f} ms, ${cost_g:.4f}")
            if shared is not None and hasattr(shared, "aclose"):
                await shared.aclose()
            if summary["budget_stop"]:
                break
    finally:
        if sampler is not None:
            await asyncio.to_thread(sampler.stop)
        store.close()
        vad_pool.stop()
    summary["valid"] = all(g["valid"] for g in summary["groups"])
    _update_validity(rp, summary, spent)
    return summary


def _row(run_id, cid, sid, cond, level, repeat, attempt, phase, r, cost) -> dict:
    return {"run_id": run_id, "config_id": cid, "sample_id": sid, "condition": cond,
            "level": level, "repeat": repeat, "attempt": attempt, "phase": phase,
            "status": r["status"], "error": r["error"], "http_status": r["http_status"],
            "text": r["text"], "endpoint_path": None, "cost_usd": cost,
            "timestamps": canonical_json(r["timestamps"]), "events": canonical_json(r["events"]),
            "raw": gz(r["raw"])}


def _update_validity(rp: RetryPlan, summary: dict, spent: float) -> None:
    v = dict(rp.validity)
    v.setdefault("retries", []).append(summary)
    v["spent_usd"] = spent
    v["valid"] = all(l["valid"] and l["rows_ok"] for l in v.get("levels", [])) and \
        all(s["valid"] for s in v["retries"])
    conn = sqlite3.connect(str(rp.db))
    conn.execute("UPDATE runs SET validity=? WHERE run_id=?", (canonical_json(v), rp.run_id))
    conn.commit()
    conn.close()
