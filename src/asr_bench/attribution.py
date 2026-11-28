"""Who caused each failed session: the vendor, our harness/network, the clip, or unknown.

Why: a failed session is excluded from WER, so a vendor that fails on hard clips
looks MORE accurate. Penalizing every failure is just as wrong when our own VAD,
event loop or network caused it. So every failure gets a label, from evidence
recorded during the run, and the ranking uses the label.

Evidence (all on one clock, `clock.now_ns`, system-wide)
  results            status, timestamps.session_start_ns / session_end_ns
  session_evidence   error text, HTTP status, WS close code, vendor request id
  net_samples        TCP/TLS connect time to every model host + a neutral host
  system_metrics     per-second event-loop lag (SysMon)
  control vendor     a mock with known behaviour run throughout (role=control)

Window of a session: [session_start - WINDOW_S, session_end + WINDOW_S].

Rules, first match wins (pure: `attribute()`):
  1 no_final_stop                                   -> harness_or_network (our VAD)
  2 every ranked model (>= 2) failed this (sample, condition), none ever succeeded
    on it, and each model has at least one failure on it with NO harness signal
                                                    -> bad_clip
  3 a harness signal in the window: a control-vendor failure, a SysMon second
    with loop lag > LOOP_LAG_FLAG_MS, or a degraded/failed neutral-host connect
                                                    -> harness_or_network
  4 no neutral-host sample in the window (cannot show the network was fine)
                                                    -> unknown
  5 vendor_error / vendor_stall / connect_error / disconnected with an HTTP status, close code
    or error message, and control + neutral healthy -> vendor
  6 timeout, control + neutral healthy, and another ranked model completed a
    session overlapping the window                  -> vendor
  7 otherwise                                       -> unknown
  8 (post-pass) unknowns concentrated on one vendor: our own trouble hits every
    vendor at once, so when one vendor holds more than SKEW_SHARE of all unknown
    failures, at least SKEW_MIN_COUNT of them, and more than SKEW_MIN_FRAC of its
    own sessions, its unknowns are relabelled  -> vendor ("unknown_concentrated")
Control-vendor failures are always harness_or_network (rule "control_failed").

"Degraded" neutral sample: connect failed, or connect time (TLS if measured,
else TCP) > max(NET_DEGRADED_FACTOR x run median, run median + NET_DEGRADED_ABS_MS).

Run validity (`summarize()`): INVALID when unknown > UNKNOWN_MAX_FRAC of ranked
sessions, or the control failure rate > CONTROL_FAIL_MAX_FRAC.

Penalized WER (`penalize()`), per (model, condition, level), latest attempt of
each session: a vendor-labelled failure counts as 100 % error (every reference
word deleted); a (sample, repeat) whose failure on ANY model is harness_or_network,
bad_clip or unknown is dropped for ALL models, so models are compared on the
same samples. Plain pooled WER (ok sessions only) stays beside it.
"""
from __future__ import annotations

import bisect
import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

VENDOR, HARNESS, BAD_CLIP, UNKNOWN = "vendor", "harness_or_network", "bad_clip", "unknown"
LABELS = (VENDOR, HARNESS, BAD_CLIP, UNKNOWN)
DROPPED = (HARNESS, BAD_CLIP, UNKNOWN)          # removed for every model in penalized WER

# Thresholds. Change them here only; the report prints them.
WINDOW_S = 10.0              # seconds either side of a failed session
NET_DEGRADED_FACTOR = 3.0    # neutral connect slower than 3x the run median ...
NET_DEGRADED_ABS_MS = 100.0  # ... and at least 100 ms above it
LOOP_LAG_FLAG_MS = 100.0     # a SysMon second whose max loop lag exceeds this
SYSMON_SPAN_S = 1.0          # a system_metrics row covers the second before t_ns
UNKNOWN_MAX_FRAC = 0.01      # run INVALID above 1 % unknown
CONTROL_FAIL_MAX_FRAC = 0.02  # run INVALID above 2 % control failures
SKEW_SHARE = 0.5             # rule 8: one vendor holds more than half of all unknowns ...
SKEW_MIN_COUNT = 3           # ... at least 3 of them ...
SKEW_MIN_FRAC = 0.005        # ... and they are more than 0.5 % of its own sessions

STREAM_ERRORS = ("vendor_error", "vendor_stall", "connect_error", "disconnected")


def constants() -> dict:
    return {"window_s": WINDOW_S, "net_degraded_factor": NET_DEGRADED_FACTOR,
            "net_degraded_abs_ms": NET_DEGRADED_ABS_MS, "loop_lag_flag_ms": LOOP_LAG_FLAG_MS,
            "unknown_max_frac": UNKNOWN_MAX_FRAC, "control_fail_max_frac": CONTROL_FAIL_MAX_FRAC,
            "skew_share": SKEW_SHARE, "skew_min_count": SKEW_MIN_COUNT, "skew_min_frac": SKEW_MIN_FRAC}


@dataclass
class Session:
    config_id: str
    model: str
    control: bool
    sample_id: str
    condition: str
    level: float
    repeat: int
    attempt: int
    phase: str
    status: str
    t0: int | None
    t1: int | None
    http_status: int | None = None
    error: str | None = None
    evidence: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        return (self.config_id, self.sample_id, self.condition, self.level, self.repeat,
                self.attempt)

    @property
    def failed(self) -> bool:
        return self.status != "ok"


@dataclass
class NetPoint:
    t_ns: int
    role: str          # "neutral", a model key, "control" (comma-joined when shared)
    ms: float | None
    ok: bool


@dataclass
class Attribution:
    label: str
    rule: str
    detail: str = ""


# ------------------------------------------------------------------ the rules
def _neutral_series(net: list[NetPoint]) -> tuple[list[int], list[bool], float | None]:
    pts = sorted((p for p in net if "neutral" in p.role.split(",")), key=lambda p: p.t_ns)
    oks = sorted(p.ms for p in pts if p.ok and p.ms is not None)
    base = oks[len(oks) // 2] if oks else None

    def degraded(p: NetPoint) -> bool:
        if not p.ok or p.ms is None or base is None:
            return True
        return p.ms > max(NET_DEGRADED_FACTOR * base, base + NET_DEGRADED_ABS_MS)
    return [p.t_ns for p in pts], [degraded(p) for p in pts], base


def _between(ts: list[int], w0: float, w1: float) -> range:
    return range(bisect.bisect_left(ts, w0), bisect.bisect_right(ts, w1))


def attribute(sessions: list[Session], net: list[NetPoint],
              lags: list[tuple[int, float]]) -> dict[tuple, Attribution]:
    """Label every failed non-warmup session. Pure: same inputs, same labels."""
    W = WINDOW_S * 1e9
    live = [s for s in sessions if s.phase != "warmup"]
    ranked = [s for s in live if not s.control]
    ctrl_fail = [(s.t0, s.t1 if s.t1 is not None else s.t0, s.key) for s in live
                 if s.control and s.failed and s.t0 is not None]
    n_t, n_bad, _ = _neutral_series(net)
    lag_pts = sorted(lags)
    lag_t = [t for t, _ in lag_pts]
    ok_spans = sorted((s.t0, s.t1 if s.t1 is not None else s.t0, s.config_id)
                      for s in ranked if not s.failed and s.t0 is not None)

    def window(s: Session):
        if s.t0 is None:
            return None
        return s.t0 - W, (s.t1 if s.t1 is not None else s.t0) + W

    def signals(s: Session) -> list[str]:
        w = window(s)
        if w is None:
            return []
        w0, w1 = w
        out = []
        if any(c0 <= w1 and c1 >= w0 and k != s.key for c0, c1, k in ctrl_fail):
            out.append("control_failed")
        if any(lag_pts[i][1] > LOOP_LAG_FLAG_MS
               for i in _between(lag_t, w0, w1 + SYSMON_SPAN_S * 1e9)):
            out.append("loop_lag")
        if any(n_bad[i] for i in _between(n_t, w0, w1)):
            out.append("neutral_degraded")
        return out

    def neutral_seen(s: Session) -> bool:
        w = window(s)
        return w is not None and len(_between(n_t, *w)) > 0

    def peers_ok(s: Session) -> bool:
        w0, w1 = window(s)
        hi = bisect.bisect_right(ok_spans, (w1, float("inf"), "￿"))
        return any(c1 >= w0 and cid != s.config_id for _, c1, cid in ok_spans[:hi])

    failed = [s for s in ranked if s.failed]
    sig = {s.key: signals(s) for s in failed}

    by_clip: dict[tuple, dict[str, list[Session]]] = defaultdict(lambda: defaultdict(list))
    for s in ranked:
        by_clip[(s.sample_id, s.condition)][s.config_id].append(s)
    bad = set()
    for clip, per in by_clip.items():
        if len(per) < 2 or any(not x.failed for ss in per.values() for x in ss):
            continue
        if all(any(x.status != "no_final_stop" and not sig[x.key] for x in ss)
               for ss in per.values()):
            bad.add(clip)

    out: dict[tuple, Attribution] = {}
    for s in failed:
        ev = s.evidence or {}
        if s.status == "no_final_stop":
            out[s.key] = Attribution(HARNESS, "no_final_stop", "live VAD never hit the stop")
        elif (s.sample_id, s.condition) in bad:
            out[s.key] = Attribution(BAD_CLIP, "failed_on_every_model",
                                     f"{len(by_clip[(s.sample_id, s.condition)])} models")
        elif sig[s.key]:
            out[s.key] = Attribution(HARNESS, "+".join(sig[s.key]))
        elif not neutral_seen(s):
            out[s.key] = Attribution(UNKNOWN, "no_neutral_evidence",
                                     "no neutral-host sample in the window")
        elif s.status in STREAM_ERRORS and (
                s.http_status is not None or ev.get("http_status") is not None
                or ev.get("ws_close_code") is not None or (s.error or ev.get("error_text"))):
            hs = s.http_status if s.http_status is not None else ev.get("http_status")
            out[s.key] = Attribution(VENDOR, "vendor_error_healthy",
                                     f"HTTP {hs}" if hs is not None else (s.error or "")[:120])
        elif s.status == "timeout" and peers_ok(s):
            out[s.key] = Attribution(VENDOR, "timeout_peers_ok",
                                     "other models answered in the same window")
        elif s.status == "timeout":
            out[s.key] = Attribution(UNKNOWN, "timeout_no_peer_evidence")
        else:
            out[s.key] = Attribution(UNKNOWN, "no_vendor_evidence")
    for s in live:
        if s.control and s.failed:
            out[s.key] = Attribution(HARNESS, "control_failed", "known-behaviour mock failed")
    _concentrated_unknowns(ranked, out)
    return out


def _concentrated_unknowns(ranked: list[Session], out: dict[tuple, Attribution]) -> None:
    """Rule 8: relabel one vendor's unknowns as vendor when they are concentrated on it."""
    if len({s.model for s in ranked}) < 2:
        return                              # nothing to compare against
    unk = defaultdict(list)
    for s in ranked:
        a = out.get(s.key)
        if a is not None and a.label == UNKNOWN:
            unk[s.model].append(s.key)
    total = sum(len(v) for v in unk.values())
    n_sess = defaultdict(int)
    for s in ranked:
        n_sess[s.model] += 1
    for model, keys in unk.items():
        share, frac = len(keys) / total, len(keys) / n_sess[model]
        if share > SKEW_SHARE and len(keys) >= SKEW_MIN_COUNT and frac > SKEW_MIN_FRAC:
            for k in keys:
                prev = out[k]
                out[k] = Attribution(VENDOR, "unknown_concentrated",
                                     f"{len(keys)}/{total} unknowns on {model} "
                                     f"({frac:.1%} of its sessions); was {prev.rule}")


def summarize(sessions: list[Session], attrs: dict[tuple, Attribution],
              control_configured: bool) -> dict:
    live = [s for s in sessions if s.phase != "warmup"]
    ranked = [s for s in live if not s.control]
    ctrl = [s for s in live if s.control]
    counts = {lab: 0 for lab in LABELS}
    for s in ranked:
        if s.failed:
            counts[attrs[s.key].label] += 1
    n = len(ranked)
    unknown_frac = counts[UNKNOWN] / n if n else 0.0
    c_fail = sum(s.failed for s in ctrl)
    c_rate = c_fail / len(ctrl) if ctrl else None
    reasons = []
    if unknown_frac > UNKNOWN_MAX_FRAC:
        reasons.append(f"unknown failures {unknown_frac:.1%} of sessions > {UNKNOWN_MAX_FRAC:.0%}")
    if c_rate is not None and c_rate > CONTROL_FAIL_MAX_FRAC:
        reasons.append(f"control vendor failed {c_rate:.1%} > {CONTROL_FAIL_MAX_FRAC:.0%}")
    notes = []
    if not control_configured:
        notes.append("no control vendor configured: harness trouble is visible only through "
                     "loop lag and the neutral host")
    elif not ctrl:
        notes.append("control vendor configured but ran no sessions")
    return {"sessions": n, "failed": sum(counts.values()), "by_label": counts,
            "unknown_frac": round(unknown_frac, 6),
            "control": {"sessions": len(ctrl), "failed": c_fail,
                        "fail_rate": None if c_rate is None else round(c_rate, 6)},
            "valid": not reasons, "reasons": reasons, "notes": notes,
            "constants": constants()}


# ------------------------------------------------------------- penalized WER
def penalize(groups: dict[tuple, list[dict]], attrs: dict[tuple, Attribution],
             wer: dict[tuple, object], ref_words, lang_of: dict | None = None) -> dict[tuple, dict]:
    """groups: (cid, cond, level) -> latest-attempt rows of RANKED models.
    wer: (cid, sample, cond, level, repeat) -> WerResult. ref_words(sample_id) -> int.
    lang_of: group -> language; models are paired only within one language."""
    def label(cid, r):
        a = attrs.get((cid, r["sample_id"], r["condition"], r["level"], r["repeat"],
                       r["attempt"]))
        return a.label if a else UNKNOWN

    by_cl: dict[tuple, list[tuple]] = defaultdict(list)
    for (cid, cond, level) in groups:
        lang = (lang_of or {}).get((cid, cond, level), "")
        by_cl[(lang, cond, level)].append(cid)
    out = {}
    for (_lang, cond, level), cids in by_cl.items():
        keysets = [{(r["sample_id"], r["repeat"]) for r in groups[(cid, cond, level)]}
                   for cid in cids]
        common = set.intersection(*keysets) if keysets else set()
        drop = set()
        for cid in cids:
            for r in groups[(cid, cond, level)]:
                if r["status"] != "ok" and label(cid, r) in DROPPED:
                    drop.add((r["sample_id"], r["repeat"]))
        for cid in cids:
            errors = ref = 0
            n_kept = n_pen = n_unscored = 0
            items: dict[tuple, tuple[int, int]] = {}
            for r in groups[(cid, cond, level)]:
                k = (r["sample_id"], r["repeat"])
                if k not in common or k in drop:
                    continue
                if r["status"] == "ok":
                    w = wer.get((cid, r["sample_id"], cond, level, r["repeat"]))
                    if w is None:
                        n_unscored += 1
                        continue
                    items[k] = (w.errors, w.ref_words)
                else:                          # vendor-labelled: every word deleted
                    n = ref_words(r["sample_id"])
                    items[k] = (n, n)
                    n_pen += 1
                errors += items[k][0]
                ref += items[k][1]
                n_kept += 1
            out[(cid, cond, level)] = {
                "_items": items,
                "penalized_wer": None if ref == 0 or not wer else round(errors / ref, 4),
                "kept": n_kept, "penalized": n_pen, "dropped_all_models": len(drop),
                "unpaired": len({(r["sample_id"], r["repeat"])
                                 for r in groups[(cid, cond, level)]} - common),
                "unscored": n_unscored}
    return out


# --------------------------------------------------------------------- the db
def available(run_config_json: str | None) -> bool:
    """Runs recorded before attribution (no network_probe key) keep their old report."""
    try:
        return "network_probe" in json.loads(run_config_json or "{}")
    except ValueError:
        return False


def _t(ts: dict, start: bool) -> int | None:
    k = "session_start_ns" if start else "session_end_ns"
    if ts.get(k) is not None:
        return int(ts[k])
    vals = [v for kk, v in ts.items() if kk.endswith("_ns") and isinstance(v, (int, float))]
    if not vals:
        return None
    return int(min(vals) if start else max(vals))


def load(conn: sqlite3.Connection, run_id: str):
    """Sessions (every attempt), neutral/model net points and loop-lag points of a run."""
    cfgs = {r[0]: json.loads(r[1]) for r in conn.execute(
        "SELECT config_id, config FROM model_configs WHERE config_id IN "
        "(SELECT DISTINCT config_id FROM results WHERE run_id=?)", (run_id,))}
    ev = {}
    for r in conn.execute("SELECT config_id, sample_id, condition, level, repeat, attempt, "
                          "error_text, http_status, ws_close_code, ws_close_reason, request_id, "
                          "exception_type, detail, t_start_ns, t_end_ns FROM session_evidence "
                          "WHERE run_id=?", (run_id,)):
        d = json.loads(r[12] or "{}")
        d.update({k: v for k, v in zip(("error_text", "http_status", "ws_close_code",
                                        "ws_close_reason", "request_id", "exception_type"),
                                       r[6:12]) if v is not None})
        ev[tuple(r[:6])] = d
    sessions = []
    for r in conn.execute("SELECT config_id, sample_id, condition, level, repeat, attempt, "
                          "phase, status, http_status, error, timestamps FROM results "
                          "WHERE run_id=? ORDER BY config_id, condition, level, repeat, "
                          "sample_id, attempt", (run_id,)):
        cfg = cfgs[r[0]]
        ts = json.loads(r[10] or "{}")
        sessions.append(Session(r[0], cfg["key"], cfg.get("role") == "control", r[1], r[2],
                                r[3], r[4], r[5], r[6], r[7], _t(ts, True), _t(ts, False),
                                r[8], r[9], ev.get(tuple(r[:6]), {})))
    net = [NetPoint(r[0], r[1], r[2] if r[2] is not None else r[3], bool(r[4]))
           for r in conn.execute("SELECT t_ns, role, tls_ms, tcp_ms, ok FROM net_samples "
                                 "WHERE run_id=? ORDER BY t_ns", (run_id,))]
    lags = [(r[0], r[1] or 0.0) for r in conn.execute(
        "SELECT t_ns, loop_lag_max_ms FROM system_metrics WHERE run_id=? ORDER BY t_ns",
        (run_id,))]
    return cfgs, sessions, net, lags


def analyze(conn: sqlite3.Connection, run_id: str) -> dict:
    """Everything the report needs, deterministic for `verify`."""
    run_config = conn.execute("SELECT run_config FROM runs WHERE run_id=?", (run_id,)).fetchone()
    rc = json.loads(run_config[0] or "{}") if run_config else {}
    cfgs, sessions, net, lags = load(conn, run_id)
    attrs = attribute(sessions, net, lags)
    summary = summarize(sessions, attrs, bool(rc.get("control")))
    _, bad, base = _neutral_series(net)
    summary["network"] = {"neutral_samples": len(bad), "neutral_degraded": sum(bad),
                          "neutral_median_ms": None if base is None else round(base, 2),
                          "probe": rc.get("network_probe")}
    return {"cfgs": cfgs, "sessions": sessions, "attrs": attrs, "summary": summary}


def write(db: Path, run_id: str) -> dict:
    """Store labels in failure_attribution + run_attribution (new tables, own rows)."""
    from .storage import canonical_json, connect
    conn = connect(Path(db))
    try:
        a = analyze(conn, run_id)
        conn.execute("DELETE FROM failure_attribution WHERE run_id=?", (run_id,))
        by_key = {s.key: s for s in a["sessions"]}
        conn.executemany(
            "INSERT OR REPLACE INTO failure_attribution VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(run_id, *k, by_key[k].status, v.label, v.rule, v.detail)
             for k, v in sorted(a["attrs"].items(), key=lambda kv: str(kv[0]))])
        conn.execute("INSERT OR REPLACE INTO run_attribution VALUES (?,?,?,?)",
                     (run_id, datetime.now(timezone.utc).isoformat(),
                      int(a["summary"]["valid"]), canonical_json(a["summary"])))
        conn.commit()
    finally:
        conn.close()
    return a["summary"]
