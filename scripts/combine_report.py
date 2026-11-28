"""Combine several scored runs into one final table set, taking each vendor/level from the run
that holds its final sessions (a later re-run or redo replaces the main run's rows).

  uv run python scripts/combine_report.py --db results/eu.sqlite --out results/final-report \
      --source RUN SCORE_ID 'include' [--source ...]

include: comma-separated model keys, each optionally @level; '*' = every model, and a leading
'-' excludes (e.g. '*,-gladia-solaria1-eu,-speechmatics-enhanced-eu@8').
Per-language rows come from report.aggregate (the same numbers as `asr-bench report`).
Vendor rows pool all languages: WER/semantic WER pooled over words; latency percentiles over
completed sessions with phase=sustain (ramp/cooldown and serial retries excluded, as in the report).
Reads only; spends nothing.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asr_bench.metrics import latency as L  # noqa: E402
from asr_bench.report.aggregate import aggregate  # noqa: E402
from asr_bench.storage import connect  # noqa: E402


def selector(spec: str):
    inc, exc = [], []
    for t in [x.strip() for x in spec.split(",") if x.strip()]:
        (exc if t.startswith("-") else inc).append(t.lstrip("-"))

    def hit(rules, key, level):
        for r in rules:
            k, _, lv = r.partition("@")
            if (k == "*" or k == key) and (not lv or float(lv) == float(level)):
                return True
        return False
    return lambda key, level: hit(inc, key, level) and not hit(exc, key, level)


def pct(v, p):
    return round(L.percentile(v, p), 1) if v else None


def vendor_rows(db, run_id, score_id, keep):
    conn = connect(Path(db))
    cfgs = {r["config_id"]: json.loads(r["config"]) for r in conn.execute("SELECT * FROM model_configs")}
    latest = {}
    first = {}
    for r in conn.execute("SELECT config_id,sample_id,condition,level,repeat,attempt,phase,status,"
                          "timestamps,events,cost_usd FROM results WHERE run_id=? AND phase!='warmup'",
                          (run_id,)):
        cfg = cfgs[r["config_id"]]
        if cfg.get("role") == "control" or not keep(cfg["key"], r["level"]):
            continue
        k = (r["config_id"], r["sample_id"], r["condition"], r["level"], r["repeat"])
        if r["attempt"] == 0:
            first[k] = r["status"]
        if k not in latest or r["attempt"] > latest[k]["attempt"]:
            latest[k] = dict(r)
    wer = defaultdict(lambda: [0, 0])
    for r in conn.execute("SELECT config_id,condition,level,ref_words,sub+del+ins e FROM wer_metrics WHERE score_id=?",
                          (score_id,)):
        if keep(cfgs[r["config_id"]]["key"], r["level"]):
            a = wer[(cfgs[r["config_id"]]["key"], r["condition"], r["level"])]; a[0] += r["ref_words"]; a[1] += r["e"]
    sem = defaultdict(lambda: [0, 0, 0])
    for r in conn.execute("SELECT config_id,condition,level,ref_words,errors FROM semantic_wer WHERE score_id=?",
                          (score_id,)):
        if keep(cfgs[r["config_id"]]["key"], r["level"]):
            a = sem[(cfgs[r["config_id"]]["key"], r["condition"], r["level"])]
            a[0] += r["ref_words"]; a[1] += r["errors"]; a[2] += 1
    g = defaultdict(list)
    for k, r in latest.items():
        g[(cfgs[k[0]]["key"], k[2], k[3])].append((k, r))
    out = []
    for (key, cond, level), items in sorted(g.items()):
        cfg = next(cfgs[k[0]] for k, _ in items)
        ok = [r for _, r in items if r["status"] == "ok"]
        head = []
        for r in ok:
            if r["phase"] != "sustain":
                continue
            h = L.compute(cfg["mode"], json.loads(r["timestamps"]), json.loads(r["events"])).get("headline_ms")
            if h is not None:
                head.append(h)
        ft = [first[k] for k, _ in items if k in first]
        w, s = wer[(key, cond, level)], sem[(key, cond, level)]
        price = cfg.get("price") or {}
        out.append({
            "model": key, "provider": cfg.get("provider"), "condition": cond, "level": level,
            "source_run": run_id, "score_id": score_id,
            "attempted": len(items), "completed": len(ok),
            "completion": round(len(ok) / len(items), 4),
            "first_try_completion": round(sum(x == "ok" for x in ft) / len(ft), 4) if ft else None,
            "wer": round(w[1] / w[0], 4) if w[0] else None,
            "semantic_wer": round(s[1] / s[0], 4) if s[0] else None, "semantic_n": s[2],
            "latency_n": len(head), "p50_ms": pct(head, 50), "p90_ms": pct(head, 90),
            "p95_ms": pct(head, 95), "p99_ms": pct(head, 99),
            "usd_per_hour": round(price["usd"] * 60, 3) if price.get("unit") == "per_minute" else None,
            "cost_usd_recorded": round(sum(r["cost_usd"] or 0 for _, r in items), 4),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="results/eu.sqlite")
    ap.add_argument("--out", default="results/final-report")
    ap.add_argument("--source", nargs=3, action="append", metavar=("RUN", "SCORE", "INCLUDE"), required=True)
    ap.add_argument("--resamples", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    vendors, langs, sources = [], [], []
    for run_id, sid, spec in a.source:
        keep = selector(spec)
        agg = aggregate(Path(a.db), run_id, sid, resamples=a.resamples)
        lr = [dict(r, source_run=run_id) for r in agg["rows"] if keep(r["model"], r["level"])]
        langs += lr
        vendors += vendor_rows(a.db, run_id, sid, keep)
        sources.append({"run_id": run_id, "score_id": sid, "include": spec, "rows": len(lr),
                        "validity_valid": agg["run"]["validity"].get("valid")})
        print(f"{run_id} {sid}: {len(lr)} per-language rows", file=sys.stderr)
    dup = defaultdict(list)
    for v in vendors:
        dup[(v["model"], v["condition"], v["level"])].append(v["source_run"])
    clash = {f"{k}": s for k, s in dup.items() if len(s) > 1}
    if clash:
        raise SystemExit(f"a vendor/condition/level comes from more than one source: {clash}")
    (out / "combined.json").write_text(json.dumps({"sources": sources, "vendors": vendors, "languages": langs},
                                                  indent=1, default=str), encoding="utf-8")
    with open(out / "vendors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(vendors[0])); w.writeheader(); w.writerows(vendors)
    cols = ["model", "lang", "condition", "level", "source_run", "attempted", "completed", "completion",
            "first_try_completion", "pooled_wer", "semantic_wer", "semantic_n", "olb_wer", "cer"]
    with open(out / "languages.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["p50_ms", "p95_ms"], extrasaction="ignore"); w.writeheader()
        for r in langs:
            w.writerow({**r, "p50_ms": r["latency"].get("p50"), "p95_ms": r["latency"].get("p95")})
    print(out / "combined.json")


if __name__ == "__main__":
    main()
