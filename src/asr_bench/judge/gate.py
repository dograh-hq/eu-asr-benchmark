"""Judge gate: run the multilingual judge on data/judge_gate/<lang>.jsonl and record
whether it may score that language. scoring.py refuses a language without a pass.

A language passes when BOTH hold (constants below):
    equivalence agreement  >= MIN_EQUIVALENCE_AGREEMENT   judged 0 errors where the
                                                          pair is equivalent by construction
    perturbation agreement >= MIN_PERTURBATION_AGREEMENT  judged >= 1 error where the
                                                          pair changes meaning by construction
A pair the judge failed on (API error, unparsable after retries) counts as a
disagreement. Both thresholds are 95%: with ~42-50 equivalences and 40 perturbations per
language that allows two misses of each kind. The plan's original bar (90% against 50
human labels) is replaced by this automatic set because nobody in-house
speaks these languages; 95% is stricter because constructed pairs are easier than real
STT output.

A stored pass validates exactly one (judge_id, gate data file sha256) pair: changing the
prompt, model, sampling or the gate data requires re-running the gate.

Model ladder (configs/judge.yaml): each language is gated per model, cheapest first, and
scoring uses the first model with a stored pass (pick_models). English gates the vendored
Pipecat judge on data/judge_gate/en.jsonl the same way.

Results: results/judge-gate/<lang>.<model>.json (configs/judge.yaml
multilingual.gate_results_dir); <lang>.json for a gate run without a model name.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from . import gate_data
from .semantic_wer import JudgeUnavailable

MIN_EQUIVALENCE_AGREEMENT = 0.95
MIN_PERTURBATION_AGREEMENT = 0.95


def results_dir(cfg: dict | None = None) -> Path:
    from .multilingual import load_ml_config
    rel = (cfg or load_ml_config()).get("gate_results_dir", "results/judge-gate")
    p = Path(rel)
    return p if p.is_absolute() else gate_data.ROOT / p


def result_path(lang: str, rdir: Path | None = None, model: str | None = None) -> Path:
    return Path(rdir or results_dir()) / (f"{lang}.{model}.json" if model else f"{lang}.json")


def plan_gate(langs, per_item_usd: float, data_dir: Path | None = None) -> dict:
    """Free: pairs per language and the projected USD."""
    n = {l: len(gate_data.load(l, data_dir)) for l in langs}
    total = sum(n.values())
    return {"items": n, "total_items": total, "per_item_usd": per_item_usd,
            "projected_usd": per_item_usd * total}


def agreement(rows: list[dict]) -> dict:
    """rows: gate items with 'judged_errors' (None = judge failed)."""
    out = {}
    for label in ("equivalent", "different"):
        sel = [r for r in rows if r["label"] == label]
        ok = [r for r in sel if r["judged_errors"] is not None
              and ((r["judged_errors"] == 0) if label == "equivalent" else (r["judged_errors"] >= 1))]
        out[label] = {"n": len(sel), "agree": len(ok), "rate": (len(ok) / len(sel)) if sel else 0.0}
    by_t = {}
    for r in rows:
        t = by_t.setdefault(r["transform"], {"n": 0, "agree": 0})
        t["n"] += 1
        good = r["judged_errors"] is not None and (
            (r["judged_errors"] == 0) if r["label"] == "equivalent" else (r["judged_errors"] >= 1))
        t["agree"] += int(good)
    out["by_transform"] = by_t
    out["passed"] = (out["equivalent"]["n"] > 0 and out["different"]["n"] > 0
                     and out["equivalent"]["rate"] >= MIN_EQUIVALENCE_AGREEMENT
                     and out["different"]["rate"] >= MIN_PERTURBATION_AGREEMENT)
    return out


async def run_gate(judge, lang: str, concurrency: int = 8, max_usd: float | None = None,
                   data_dir: Path | None = None, rdir: Path | None = None, progress=print,
                   model: str | None = None) -> dict:
    """[paid] Judge every pair of one language, write and return the result.
    judge: a MultilingualJudge or a JudgeRouter. model: the ladder model being gated (names
    the result file). max_usd caps the judge's total spend, as cost_usd() reports it."""
    lang_judge = judge.judge_for(lang) if hasattr(judge, "judge_for") else judge
    items = gate_data.load(lang, data_dir)
    if not items:
        raise JudgeUnavailable(f"no gate data for {lang}: run scripts/gen_judge_gate.py {lang}")
    sem = asyncio.Semaphore(concurrency)
    rows = []

    async def one(it):
        async with sem:
            judged, err, trace = None, None, None
            if max_usd is not None and judge.cost_usd() >= max_usd:
                err = "skipped: max_usd reached"
            else:
                try:
                    res = await judge.aevaluate(it["reference"], it["hypothesis"], lang)
                    judged, trace = res["errors"], res["trace"]
                except Exception as e:          # counted as a disagreement
                    err = f"{type(e).__name__}: {e}"
            rows.append({**it, "judged_errors": judged, "error": err, "trace": trace})

    await asyncio.gather(*(one(it) for it in items))
    rows.sort(key=lambda r: r["id"])
    a = agreement(rows)
    result = {
        "lang": lang, "passed": a["passed"], "judge_id": lang_judge.judge_id, "model": model,
        "gate_version": items[0]["gate_version"], "data_sha256": gate_data.file_sha(lang, data_dir),
        "thresholds": {"equivalent": MIN_EQUIVALENCE_AGREEMENT, "different": MIN_PERTURBATION_AGREEMENT},
        "equivalent": a["equivalent"], "different": a["different"], "by_transform": a["by_transform"],
        "failed_items": sum(1 for r in rows if r["judged_errors"] is None),
        "usd": judge.cost_usd(), "utc": datetime.now(timezone.utc).isoformat(),
        "disagreements": [{k: r[k] for k in ("id", "transform", "label", "reference", "hypothesis",
                                              "judged_errors", "error", "trace")}
                          for r in rows if r["judged_errors"] is None or
                          ((r["judged_errors"] == 0) != (r["label"] == "equivalent"))],
    }
    p = result_path(lang, rdir, model)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(f"{lang}{' ' + model if model else ''}: equivalent {a['equivalent']['agree']}/{a['equivalent']['n']}  "
             f"different {a['different']['agree']}/{a['different']['n']}  "
             f"-> {'PASS' if a['passed'] else 'FAIL'}  ({p})")
    return result


def gate_status(lang: str, judge_id: str, data_dir: Path | None = None,
                rdir: Path | None = None, model: str | None = None) -> tuple[bool, str]:
    """(validated?, reason). Free; reads the stored result."""
    p = result_path(lang, rdir, model)
    if not p.exists():
        return False, "no judge-gate result (run `asr-bench judge-gate --lang %s`)" % lang
    r = json.loads(p.read_text(encoding="utf-8"))
    if r.get("judge_id") != judge_id:
        return False, "gate was run with a different judge (prompt, model or settings changed); re-run it"
    if r.get("data_sha256") != gate_data.file_sha(lang, data_dir):
        return False, "gate data changed since the gate ran; re-run it"
    if not r.get("passed"):
        return False, (f"gate FAILED (equivalent {r['equivalent']['rate']:.0%}, "
                       f"different {r['different']['rate']:.0%}; need "
                       f"{MIN_EQUIVALENCE_AGREEMENT:.0%} / {MIN_PERTURBATION_AGREEMENT:.0%})")
    return True, "passed"


def require_validated(langs, judge_id: str, configured, data_dir: Path | None = None,
                      rdir: Path | None = None) -> None:
    """Raise JudgeUnavailable naming every language the multilingual judge may not score."""
    bad = []
    for l in sorted(set(langs)):
        if l not in configured:
            bad.append(f"{l}: not in multilingual.languages in configs/judge.yaml")
            continue
        ok, why = gate_status(l, judge_id, data_dir, rdir)
        if not ok:
            bad.append(f"{l}: {why}")
    if bad:
        raise JudgeUnavailable("the multilingual judge is not validated for: " + "; ".join(bad)
                               + ". Score plain WER without --judge, or pass the judge gate first.")


def pick_models(langs, ladder, judge_id_of, configured=None, data_dir: Path | None = None,
                rdir: Path | None = None) -> tuple[dict, dict]:
    """Free. For each language, the first ladder model with a stored gate pass.
    judge_id_of(model) -> the judge_id that model's pass must carry.
    configured: languages the judge may score at all (None = any).
    Returns ({lang: model}, {lang: "why no model"}) for the languages without one."""
    picked, why = {}, {}
    for l in sorted(set(langs)):
        if configured is not None and l not in configured:
            why[l] = "not in multilingual.languages in configs/judge.yaml"
            continue
        reasons = []
        for m in ladder:
            ok, r = gate_status(l, judge_id_of(m), data_dir, rdir, model=m)
            if ok:
                picked[l] = m
                break
            reasons.append(f"{m} {r}")
        else:
            why[l] = "; ".join(reasons) if reasons else "no judge model configured"
    return picked, why
