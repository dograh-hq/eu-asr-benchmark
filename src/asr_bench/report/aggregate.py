"""Turn SQLite rows into report tables. Pure and deterministic, so `verify` can
recompute it and diff against the saved JSON [D14].

Cohorts [D24]
  attempted   every scheduled non-warmup session (primary: completion counts here)
  completed   status == ok (WER and latency are computed here, labelled so)
  latency     completed AND phase == sustain (ramp/cooldown excluded at level > 1)

Retries (`retry-failed`) add attempts to a session key. Every metric uses the
LATEST attempt; `first_try_completion` uses attempt 0 only, so a vendor outage
stays visible as a reliability number. Retries above level 1 ran without load
and carry phase=retry, so they never enter the latency cohort.

Languages: each per-language resolved config is its own row, labelled `lang`.
Comparisons pair models only within one language. Non-English rows add pooled
`olb_wer` (Open ASR Leaderboard counting, for reproducing published numbers)
and `cer`; English rows carry None for both.

Control vendor rows (config role=control) never enter rows or comparisons.
Runs recorded with failure attribution (run_config has `network_probe`) also get
an `attribution` section and per-row `penalized_wer` (see attribution.py); runs
recorded before it aggregate exactly as they always did (golden replay).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .. import attribution as A
from ..datasets.manifest import Sample
from ..metrics import latency as L
from ..metrics.stats import ci, paired_diff
from ..metrics.wer import WerResult
from ..storage import connect

PCTS = (50, 90, 95, 99)
LEN_BUCKETS = ((0, 3, "<3s"), (3, 8, "3-8s"), (8, 1e9, ">8s"))


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


def latest_score_id(conn, run_id):
    row = conn.execute("SELECT score_id FROM scores WHERE run_id=? ORDER BY created_utc DESC",
                       (run_id,)).fetchone()
    return row[0] if row else None


def aggregate(db: Path, run_id: str, score_id: str | None = None, resamples: int = 1000) -> dict:
    conn = connect(Path(db))
    run = dict(conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone())
    score_id = score_id or latest_score_id(conn, run_id)
    cfgs = {r["config_id"]: json.loads(r["config"]) for r in conn.execute(
        "SELECT * FROM model_configs WHERE config_id IN (SELECT DISTINCT config_id FROM results WHERE run_id=?)",
        (run_id,))}
    samples = {r["sample_id"]: Sample.model_validate_json(r["manifest"]) for r in conn.execute(
        "SELECT * FROM samples WHERE dataset_hash=?", (run["dataset_hash"],))}
    results = [dict(r) for r in conn.execute(
        "SELECT run_id,config_id,sample_id,condition,level,repeat,attempt,phase,status,error,text,"
        "timestamps,events,cost_usd FROM results WHERE run_id=? "
        "ORDER BY config_id,condition,level,repeat,sample_id,attempt",
        (run_id,))]
    wer = {}
    sem = {}
    variants = defaultdict(dict)     # variant -> key -> (units, errors)
    if score_id:
        for r in conn.execute("SELECT * FROM wer_variants WHERE score_id=?", (score_id,)):
            variants[r["variant"]][(r["config_id"], r["sample_id"], r["condition"], r["level"],
                                    r["repeat"])] = (r["ref_units"], r["sub"] + r["del"] + r["ins"])
        for r in conn.execute("SELECT * FROM wer_metrics WHERE score_id=?", (score_id,)):
            wer[(r["config_id"], r["sample_id"], r["condition"], r["level"], r["repeat"])] = \
                WerResult(r["ref_words"], r["sub"], r["del"], r["ins"], r["hyp_norm"], r["ref_norm"])
        for r in conn.execute("SELECT * FROM semantic_wer WHERE score_id=?", (score_id,)):
            sem[(r["config_id"], r["sample_id"], r["condition"], r["level"], r["repeat"])] = \
                (r["ref_words"], r["errors"], r["judge"])
    analysis = A.analyze(conn, run_id) if A.available(run.get("run_config")) else None
    conn.close()
    control_ids = {c for c, cfg in cfgs.items() if cfg.get("role") == "control"}
    results = [r for r in results if r["config_id"] not in control_ids]

    groups = defaultdict(list)
    cold = {}
    final: dict[tuple, dict] = {}       # session key -> latest attempt
    first: dict[tuple, dict] = {}       # session key -> attempt 0
    retry_cost = defaultdict(float)     # spend on superseded attempts still counts
    for r in results:
        r["ts"] = json.loads(r["timestamps"])
        r["ev"] = json.loads(r["events"])
        mode = cfgs[r["config_id"]]["mode"]
        r["lat"] = L.compute(mode, r["ts"], r["ev"]) if r["status"] == "ok" else {}
        if r["phase"] == "warmup":
            if r["attempt"] == 0:
                cold[(r["config_id"], r["condition"])] = r["lat"].get("headline_ms")
            continue
        key = (r["config_id"], r["condition"], r["level"], r["repeat"], r["sample_id"])
        if r["attempt"] == 0:
            first[key] = r
        prev = final.get(key)
        if prev is None or r["attempt"] > prev["attempt"]:
            if prev is not None:
                retry_cost[key[:3]] += prev["cost_usd"] or 0.0
            final[key] = r
        else:
            retry_cost[key[:3]] += r["cost_usd"] or 0.0
    for key, r in final.items():
        groups[key[:3]].append(r)
    for rs in groups.values():
        rs.sort(key=lambda r: (r["repeat"], r["sample_id"]))

    def lang_of(cid, rs):
        if "lang" in cfgs[cid]:
            return cfgs[cid]["lang"]
        langs = sorted({samples[r["sample_id"]].lang for r in rs})
        return langs[0] if len(langs) == 1 else "+".join(langs)
    glang = {k: lang_of(k[0], rs) for k, rs in groups.items()}

    def pooled_variant(name, keys):
        sel = [variants[name][k] for k in keys if k in variants.get(name, {})]
        n = sum(u for u, _ in sel)
        return None if n == 0 else sum(e for _, e in sel) / n
    olb_name = next((v for v in variants if v.startswith("olb-")), None)

    rows = []
    for (cid, cond, level), rs in sorted(groups.items(), key=lambda kv: (cfgs[kv[0][0]]["key"], glang[kv[0]], kv[0][1], kv[0][2])):
        cfg = cfgs[cid]
        ok = [r for r in rs if r["status"] == "ok"]
        statuses = defaultdict(int)
        for r in rs:
            statuses[r["status"]] += 1
        keys = [(cid, r["sample_id"], cond, level, r["repeat"]) for r in ok]
        wr = {k: wer[k] for k in keys if k in wer}

        def pooled(ids, wr=wr):
            sel = [wr[i] for i in ids if i in wr]
            n = sum(w.ref_words for w in sel)
            return None if n == 0 else sum(w.errors for w in sel) / n
        p_wer, lo, hi = ci(list(wr), pooled, resamples=resamples) if wr else (None, None, None)
        sm = {k: sem[k] for k in keys if k in sem}

        def sem_pooled(ids, sm=sm):
            sel = [sm[i] for i in ids if i in sm]
            n = sum(x[0] for x in sel)
            return None if n == 0 else sum(x[1] for x in sel) / n
        s_wer, slo, shi = ci(list(sm), sem_pooled, resamples=resamples) if sm else (None, None, None)
        lat_rows = [r for r in ok if r["phase"] == "sustain"]
        head = [r["lat"].get("headline_ms") for r in lat_rows if r["lat"].get("headline_ms") is not None]
        lat = {f"p{p}": _r(L.percentile(head, p), 2) for p in PCTS}
        lat["max"] = _r(max(head), 2) if head else None
        lat["n"] = len(head)
        for p in (95, 99):
            if len(head) >= 20:
                idx = list(range(len(head)))
                _, a, b = ci(idx, lambda ids, p=p: L.percentile([head[i] for i in ids], p),
                             resamples=resamples)
                lat[f"p{p}_ci"] = [_r(a, 2), _r(b, 2)]
            else:
                lat[f"p{p}_ci"] = None
        sec = {}
        for k in ("finalize_ack_ms", "from_finalize_ms", "aa_ms", "ttfb_ms", "vad_detect_lag_ms",
                  "first_final_ms"):
            v = [r["lat"].get(k) for r in lat_rows if r["lat"].get(k) is not None]
            if v:
                sec[k] = {"p50": _r(L.percentile(v, 50), 2), "p95": _r(L.percentile(v, 95), 2), "n": len(v)}
        slip = [r["ts"].get("slip_p99_ms") for r in rs if r["ts"].get("slip_p99_ms") is not None]
        cost = (sum(r["cost_usd"] or 0 for r in rs) + retry_cost[(cid, cond, level)]
                if all(r["cost_usd"] is not None for r in rs) else None)
        firsts = [first[(cid, cond, level, r["repeat"], r["sample_id"])] for r in rs
                  if (cid, cond, level, r["repeat"], r["sample_id"]) in first]
        retried = [r for r in rs if r["attempt"] > 0]
        audio_min = sum(samples[r["sample_id"]].duration_s for r in rs) / 60.0
        slices = {}
        for lo_s, hi_s, name in LEN_BUCKETS:
            ids = [k for k in wr if lo_s <= samples[k[1]].duration_s < hi_s]
            hb = [r["lat"].get("headline_ms") for r in lat_rows
                  if lo_s <= samples[r["sample_id"]].duration_s < hi_s and r["lat"].get("headline_ms") is not None]
            slices[name] = {"n": len(ids), "pooled_wer": _r(pooled(ids)) if ids else None,
                            "p50_ms": _r(L.percentile(hb, 50), 2)}
        rows.append({
            "config_id": cid, "model": cfg["key"], "lang": glang[(cid, cond, level)],
            "region": cfg.get("region"), "provider": cfg.get("provider", cfg["adapter"]),
            "hosting": cfg.get("hosting", "hosted"), "mode": cfg["mode"], "condition": cond,
            "level": level, "attempted": len(rs), "completed": len(ok),
            "completion": _r(len(ok) / len(rs) if rs else None),
            "first_try_completion": _r(sum(f["status"] == "ok" for f in firsts) / len(firsts)
                                       if firsts else None),
            "retried": len(retried), "recovered": sum(r["status"] == "ok" for r in retried),
            "statuses": dict(sorted(statuses.items())),
            "pooled_wer": _r(p_wer), "pooled_wer_ci": [_r(lo), _r(hi)],
            "mean_wer": _r(sum(w.wer for w in wr.values()) / len(wr)) if wr else None,
            "perfect": _r(sum(1 for w in wr.values() if w.errors == 0) / len(wr)) if wr else None,
            "sub": sum(w.sub for w in wr.values()), "del": sum(w.dele for w in wr.values()),
            "ins": sum(w.ins for w in wr.values()), "ref_words": sum(w.ref_words for w in wr.values()),
            "olb_wer": _r(pooled_variant(olb_name, keys)) if olb_name else None,
            "cer": _r(pooled_variant("cer", keys)) if "cer" in variants else None,
            "semantic_wer": _r(s_wer), "semantic_wer_ci": [_r(slo), _r(shi)], "semantic_n": len(sm),
            "latency_metric": "utterance_ms" if cfg["mode"] == "batch" else "ttfs_ms",
            "latency": lat, "latency_secondary": sec,
            "cold_ms": _r(cold.get((cid, cond)), 2),
            "slip_p99_max_ms": _r(max(slip), 2) if slip else None,
            "cost_usd": _r(cost, 6), "cost_per_1k_min": _r(cost / audio_min * 1000, 4) if cost is not None and audio_min else None,
            "slices": slices,
        })

    comparisons = []
    by_cl = defaultdict(list)
    for (cid, cond, level), rs in groups.items():
        by_cl[(glang[(cid, cond, level)], cond, level)].append(cid)
    for (lang, cond, level), cids in sorted(by_cl.items()):
        cids = sorted(cids, key=lambda c: cfgs[c]["key"])
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                a, b = cids[i], cids[j]
                ra = {(r["sample_id"], r["repeat"]): r for r in groups[(a, cond, level)]}
                rb = {(r["sample_id"], r["repeat"]): r for r in groups[(b, cond, level)]}
                both = sorted(k for k in ra if k in rb and ra[k]["status"] == "ok" and rb[k]["status"] == "ok"
                              and (a, k[0], cond, level, k[1]) in wer and (b, k[0], cond, level, k[1]) in wer)
                if len(both) < 2:
                    continue

                def pw(cid):
                    def f(ids):
                        sel = [wer[(cid, s, cond, level, rep)] for s, rep in ids]
                        n = sum(w.ref_words for w in sel)
                        return None if n == 0 else sum(w.errors for w in sel) / n
                    return f
                d_wer = paired_diff(both, pw(a), pw(b), resamples=resamples)
                lat_both = [k for k in both if ra[k]["phase"] == "sustain" and rb[k]["phase"] == "sustain"
                            and ra[k]["lat"].get("headline_ms") is not None and rb[k]["lat"].get("headline_ms") is not None]

                def p95(src):
                    return lambda ids: L.percentile([src[k]["lat"]["headline_ms"] for k in ids], 95)
                d_p95 = paired_diff(lat_both, p95(ra), p95(rb), resamples=resamples) if len(lat_both) >= 20 else None
                comparisons.append({
                    "lang": lang, "condition": cond, "level": level, "a": cfgs[a]["key"], "b": cfgs[b]["key"],
                    "n_paired": len(both),
                    "pooled_wer_diff": {k: _r(v) if isinstance(v, float) else v for k, v in d_wer.items()},
                    "p95_ms_diff": None if d_p95 is None else {k: _r(v, 2) if isinstance(v, float) else v for k, v in d_p95.items()},
                })
    phone_line = _phone_line(groups, glang, cfgs, wer, sem, resamples)
    validity = json.loads(run["validity"]) if run.get("validity") else {}
    out = {
        "run": {"run_id": run_id, "created_utc": run["created_utc"], "dataset": run["dataset_name"],
                "dataset_hash": run["dataset_hash"], "stop_secs": run["stop_secs"],
                "instance": json.loads(run["instance"] or "{}"), "clock": json.loads(run["clock"] or "{}"),
                "network": json.loads(run["network"] or "{}"), "validity": validity,
                "score_id": score_id, "n_samples": len(samples),
                "reference_origin": sorted({s.metadata.get("reference_origin", "?") for s in samples.values()}),
                "reviewed_frac": _r(sum(s.reviewed for s in samples.values()) / max(1, len(samples))),
                "split": sorted({s.split for s in samples.values()})},
        "rows": rows, "comparisons": comparisons, "phone_line": phone_line,
    }
    if analysis is not None:
        out["attribution"] = attribution_section(analysis, groups, rows, wer, samples, cfgs,
                                                 resamples, glang)
    return out


def attribution_section(an: dict, groups: dict, rows: list[dict], wer: dict, samples: dict,
                        cfgs: dict, resamples: int, glang: dict | None = None) -> dict:
    """Labels per model, penalized WER (adds `penalized_wer` to each row), failures list."""
    from ..metrics.wer import utterance_wer
    attrs = an["attrs"]
    refs: dict[str, int] = {}

    def ref_words(sid: str) -> int:
        if sid not in refs:
            s = samples[sid]
            refs[sid] = utterance_wer(s.reference, "", s.reference_alternatives).ref_words
        return refs[sid]

    glang = glang or {}
    pen = A.penalize(groups, attrs, wer, ref_words, glang)
    live = [s for s in an["sessions"] if s.phase != "warmup"]
    models = []
    for r in rows:
        g = (r["config_id"], r["condition"], r["level"])
        mine = [s for s in live if (s.config_id, s.condition, s.level) == g]
        labels = {lab: 0 for lab in A.LABELS}
        first = {lab: 0 for lab in A.LABELS}
        for s in mine:
            if s.failed:
                labels[attrs[s.key].label] += 1
                if s.attempt == 0:
                    first[attrs[s.key].label] += 1
        p = {k: v for k, v in pen.get(g, {}).items() if not k.startswith("_")}
        r["penalized_wer"] = p.get("penalized_wer")
        r["failure_labels"] = labels
        models.append({"model": r["model"], "lang": r.get("lang"), "condition": r["condition"], "level": r["level"],
                       "attempted": r["attempted"], "completion": r["completion"],
                       "first_try_completion": r["first_try_completion"],
                       "pooled_wer": r["pooled_wer"], **p,
                       "labels_all_attempts": labels, "labels_first_try": first})
    pcmp = []
    by_cl = defaultdict(list)
    for g in pen:
        by_cl[(glang.get(g, ""), g[1], g[2])].append(g[0])
    for (lang, cond, level), cids in sorted(by_cl.items()):
        cids = sorted(cids, key=lambda c: cfgs[c]["key"])
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                ia, ib = pen[(cids[i], cond, level)]["_items"], pen[(cids[j], cond, level)]["_items"]
                both = sorted(k for k in ia if k in ib)
                if len(both) < 2:
                    continue

                def pw(items):
                    def f(ids):
                        n = sum(items[k][1] for k in ids)
                        return None if n == 0 else sum(items[k][0] for k in ids) / n
                    return f
                d = paired_diff(both, pw(ia), pw(ib), resamples=resamples)
                pcmp.append({"lang": lang, "condition": cond, "level": level, "a": cfgs[cids[i]]["key"],
                             "b": cfgs[cids[j]]["key"], "n_paired": len(both),
                             "penalized_wer_diff": {k: _r(v) if isinstance(v, float) else v
                                                    for k, v in d.items()}})
    fails = []
    for s in sorted((s for s in live if s.failed),
                    key=lambda s: (s.control, s.model, s.condition, s.level, s.repeat,
                                   s.sample_id, s.attempt)):
        a, ev = attrs[s.key], s.evidence or {}
        fails.append({"model": s.model, "control": s.control, "sample_id": s.sample_id,
                      "condition": s.condition, "level": s.level, "repeat": s.repeat,
                      "attempt": s.attempt, "status": s.status, "label": a.label,
                      "rule": a.rule, "detail": a.detail,
                      "http_status": s.http_status if s.http_status is not None
                      else ev.get("http_status"),
                      "ws_close_code": ev.get("ws_close_code"),
                      "request_id": ev.get("request_id"),
                      "error": (s.error or ev.get("error_text") or "")[:160]})
    return {"summary": an["summary"], "models": models, "penalized_comparisons": pcmp,
            "failures": fails[:500], "n_failures": len(fails)}


def _phone_line(groups: dict, glang: dict, cfgs: dict, wer: dict, sem: dict,
                resamples: int) -> list[dict]:
    """How much worse each model gets through each phone-line condition than on clean
    (native) audio: per model, language and level, paired on the same samples that
    completed in both conditions. Differences are phone minus clean."""
    out = []
    for (cid, cond, level), rs in sorted(groups.items(), key=lambda kv: (cfgs[kv[0][0]]["key"], glang[kv[0]], kv[0][1], kv[0][2])):
        if cond == "native" or (cid, "native", level) not in groups or cfgs[cid].get("role") == "control":
            continue
        rp = {(r["sample_id"], r["repeat"]): r for r in rs}
        rn = {(r["sample_id"], r["repeat"]): r for r in groups[(cid, "native", level)]}
        both = sorted(k for k in rp if k in rn and rp[k]["status"] == "ok" and rn[k]["status"] == "ok"
                      and (cid, k[0], cond, level, k[1]) in wer and (cid, k[0], "native", level, k[1]) in wer)
        if len(both) < 2:
            continue

        def pooled(c, table):
            def f(ids):
                sel = [table[(cid, s, c, level, rep)] for s, rep in ids if (cid, s, c, level, rep) in table]
                if table is wer:
                    n, e = sum(w.ref_words for w in sel), sum(w.errors for w in sel)
                else:
                    n, e = sum(x[0] for x in sel), sum(x[1] for x in sel)
                return None if n == 0 else e / n
            return f

        def fmt(d, nd):
            return {k: _r(v, nd) if isinstance(v, float) else v for k, v in d.items()}
        d_wer = paired_diff(both, pooled(cond, wer), pooled("native", wer), resamples=resamples)
        sem_both = [k for k in both if (cid, k[0], cond, level, k[1]) in sem and (cid, k[0], "native", level, k[1]) in sem]
        d_sem = (paired_diff(sem_both, pooled(cond, sem), pooled("native", sem), resamples=resamples)
                 if len(sem_both) >= 2 else None)
        lat = [k for k in both if rp[k]["phase"] == "sustain" and rn[k]["phase"] == "sustain"
               and rp[k]["lat"].get("headline_ms") is not None and rn[k]["lat"].get("headline_ms") is not None]

        def p50(src):
            return lambda ids: L.percentile([src[k]["lat"]["headline_ms"] for k in ids], 50)
        d_p50 = paired_diff(lat, p50(rp), p50(rn), resamples=resamples) if len(lat) >= 20 else None
        out.append({"model": cfgs[cid]["key"], "lang": glang[(cid, cond, level)], "condition": cond,
                    "level": level, "n_paired": len(both),
                    "clean_wer": _r(pooled("native", wer)(both)), "phone_wer": _r(pooled(cond, wer)(both)),
                    "wer_diff": fmt(d_wer, 4),
                    "semantic_wer_diff": None if d_sem is None else fmt(d_sem, 4),
                    "p50_ms_diff": None if d_p50 is None else fmt(d_p50, 2)})
    return out
