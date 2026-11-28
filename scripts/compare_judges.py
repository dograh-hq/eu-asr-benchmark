"""Free. Haiku vs Sonnet judge comparison report (markdown) from:
  1. the judge gate files results/judge-gate/<lang>.<model>.json (known right answers), and
  2. two scores of the same run, one per judge model (score --judge --judge-model ...).

usage: python scripts/compare_judges.py DB --pair RUN_ID HAIKU_SCORE SONNET_SCORE
                                          [--pair ...] [--out FILE]
Pairs are pooled (e.g. the main smoke run plus a re-run of one vendor).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

GATE_DIR = Path("results/judge-gate")
MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5"]
LANGS = ["de", "fr", "en", "it", "es", "nl"]


def gate_section() -> list[str]:
    out = ["## 1. Judge self-check (pairs with known answers)", "",
           "Pass bar: 95% on both pair types. *Equivalent* = same meaning, judge must say 0 errors; "
           "*different* = meaning changed, judge must find an error.", "",
           "| Lang | Model | Equivalent | Different | Result | Cost |", "|---|---|---|---|---|---|"]
    for l in LANGS:
        for m in MODELS:
            p = GATE_DIR / f"{l}.{m}.json"
            if not p.exists():
                out.append(f"| {l} | {m} | – | – | not run | – |")
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            e, d = r["equivalent"], r["different"]
            out.append(f"| {l} | {m} | {e['agree']}/{e['n']} ({e['rate']:.1%}) | "
                       f"{d['agree']}/{d['n']} ({d['rate']:.1%}) | "
                       f"{'PASS' if r['passed'] else 'FAIL'} | ${r.get('usd', 0):.3f} |")
    return out


def lang_of(manifest: str) -> str:
    return json.loads(manifest)["languages"][0]


def smoke_section(db: str, pairs) -> list[str]:
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    langs, rows = {}, defaultdict(dict)
    for run_id, sa, sb in pairs:
        langs.update({r["sample_id"]: lang_of(r["manifest"]) for r in c.execute(
            "SELECT s.sample_id, s.manifest FROM samples s JOIN runs u ON u.dataset_hash = s.dataset_hash "
            "WHERE u.run_id=?", (run_id,))})
        for sid, tag in ((sa, "a"), (sb, "b")):
            for r in c.execute("SELECT config_id, sample_id, condition, level, repeat, errors, ref_words, wer "
                               "FROM semantic_wer WHERE score_id=?", (sid,)):
                rows[(run_id, r["config_id"], r["sample_id"], r["condition"], r["level"], r["repeat"])][tag] = r
    both = {k[1:]: v for k, v in rows.items() if "a" in v and "b" in v}
    out = ["", "## 2. Same smoke-test transcripts judged by both models", "",
           "A = Claude Haiku 5.5, B = Claude Sonnet 5.5. Runs/scores: "
           + "; ".join(f"`{r}` (A `{a}`, B `{b}`)" for r, a, b in pairs)
           + f". {len(both)} transcripts judged by both "
           f"({len(rows) - len(both)} judged by only one, left out).", "",
           "| Lang | Transcripts | Sem. WER A | Sem. WER B | Same error count | Same error/no-error call |",
           "|---|---|---|---|---|---|"]
    by_lang = defaultdict(list)
    for k, v in both.items():
        by_lang[langs.get(k[1], "?")].append(v)
    tot = []
    for l in LANGS + sorted(set(by_lang) - set(LANGS)):
        v = by_lang.get(l)
        if not v:
            continue
        tot += v
        out.append(_row(l, v))
    if tot:
        out.append(_row("**all**", tot))
    # per model x condition
    out += ["", "### By vendor and audio type (semantic WER, A vs B)", "",
            "| Vendor | Audio | n | Sem. WER A | Sem. WER B |", "|---|---|---|---|---|"]
    grp = defaultdict(list)
    for k, v in both.items():
        grp[(k[0], k[2])].append(v)
    for (cfg, cond), v in sorted(grp.items()):
        out.append(f"| {cfg} | {cond} | {len(v)} | {_pooled(v, 'a'):.2%} | {_pooled(v, 'b'):.2%} |")
    return out


def _pooled(v, t):
    w = sum(x[t]["ref_words"] for x in v)
    return sum(x[t]["errors"] for x in v) / w if w else 0.0


def _row(l, v):
    same = sum(1 for x in v if x["a"]["errors"] == x["b"]["errors"])
    call = sum(1 for x in v if (x["a"]["errors"] == 0) == (x["b"]["errors"] == 0))
    return (f"| {l} | {len(v)} | {_pooled(v, 'a'):.2%} | {_pooled(v, 'b'):.2%} | "
            f"{same}/{len(v)} ({same / len(v):.0%}) | {call}/{len(v)} ({call / len(v):.0%}) |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--pair", nargs=3, action="append", required=True,
                    metavar=("RUN_ID", "HAIKU_SCORE", "SONNET_SCORE"))
    ap.add_argument("--out")
    a = ap.parse_args()
    lines = ["# Judge comparison: Claude Haiku 5.5 vs Claude Sonnet 5.5", ""] + gate_section() \
        + smoke_section(a.db, a.pair)
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
