"""Scoring pass over a finished run. Each pass gets an immutable score_id [D26].

score_id = sha256(run_id, normalizer version, judge fingerprint or "none",
                  scorer version, judged subset rule, retry attempts if any)
Re-scoring with the same versions overwrites the same rows (idempotent);
changing any version creates a new score_id and never mixes with the old one.
A run that gained retry attempts scores to a new score_id, so a report made
before the retry can never be silently overwritten.

Languages: each sample is scored in its own language (en-1 for English, ml-1
otherwise); non-English rows also get OLB-compatible WER and CER in
wer_variants. The normalizer part of the score_id stays "en-1" for an
all-English run, so English score_ids never change. The vendored Pipecat judge
judges English exactly as before. Other languages go to the multilingual judge
(judge/multilingual.py), and only languages listed in configs/judge.yaml with a
stored judge-gate pass for the current judge (judge/gate.py); any other judged
language makes the whole --judge pass refuse (JudgeUnavailable) before anything
is written. A mixed run's judge fingerprint names both judges; each
semantic_wer row records the judge that produced it.

Only the LATEST attempt of each (config, sample, condition, level, repeat) is
scored: a retried session is judged on its final transcript.

Judged subset (all deterministic, the same sentences for every model and condition):
    judge_levels      levels judged in full, or on judge_full_n sentences per language
    judge_full_n      e.g. 50: per language, the first 50 sample ids in a seeded order
    judge_sample_frac seeded fraction judged at the other levels (0 = none)
    skip_exact        a transcript equal to the reference after the plain-WER
                      normalizer gets semantic WER 0 without a judge call (the judge
                      can only agree); its row's trace says so. Part of the score_id.

Judge spend [paid]:
    plan_judge()   free: counts transcripts to judge and projects USD
    score_run()    preflight first (key, credits, model), then WER, then the
                   judge with bounded concurrency; stops launching items once
                   judge_max_usd is reached (overshoot <= concurrency items);
                   writes measured cost to judge-cost.json beside the DB
    JudgeStatus    live progress for `asr-bench watch`: judge-status-<run_id>.json
                   beside the DB (state, spend vs cap, items, batches, failures),
                   rewritten at most every 2 s; best effort, never fails scoring
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .datasets.manifest import Sample
from .metrics.normalize import NORMALIZER_VERSION
from .metrics.normalize_ml import ML_VERSION
from .metrics.olb.multilingual import OLB_VERSION
from .metrics.wer import utterance_wer, variant_counts
from .storage import canonical_json, connect

SCORER_VERSION = "1"


def normalizer_key(langs) -> str:
    """'en-1' for English-only runs (unchanged ids); otherwise every version used."""
    langs = set(langs) or {"en"}
    if langs == {"en"}:
        return NORMALIZER_VERSION
    parts = ([NORMALIZER_VERSION] if "en" in langs else []) + [ML_VERSION, OLB_VERSION]
    return "+".join(parts)


def _lang_of(row) -> str:
    return Sample.model_validate_json(row["manifest"]).lang


def score_id_for(run_id: str, judge_fp: str, subset: dict, attempts: int = 0,
                 norm: str = NORMALIZER_VERSION) -> str:
    key = {"run": run_id, "norm": norm, "judge": judge_fp,
           "scorer": SCORER_VERSION, "subset": subset}
    if attempts:
        key["attempts"] = attempts
    return hashlib.sha256(canonical_json(key).encode()).hexdigest()[:16]


def _rows(conn, run_id):
    """Latest attempt per session key, warm-ups excluded."""
    return conn.execute("""
        SELECT r.*, s.manifest, json_extract(mc.config, '$.key') AS model_key FROM results r
        JOIN runs u ON u.run_id = r.run_id
        JOIN samples s ON s.dataset_hash = u.dataset_hash AND s.sample_id = r.sample_id
        LEFT JOIN model_configs mc ON mc.config_id = r.config_id
        WHERE r.run_id = ? AND r.phase != 'warmup'
          AND COALESCE(json_extract(mc.config, '$.role'), '') != 'control'
          AND r.attempt = (SELECT MAX(x.attempt) FROM results x
                           WHERE x.run_id = r.run_id AND x.config_id = r.config_id
                             AND x.sample_id = r.sample_id AND x.condition = r.condition
                             AND x.level = r.level AND x.repeat = r.repeat
                             AND x.phase != 'warmup')""", (run_id,)).fetchall()


def parse_exclude(spec) -> list[str]:
    """--exclude: comma-separated model keys, each optionally @level ("gladia-x,speechmatics-y@8")."""
    if not spec:
        return []
    items = spec.split(",") if isinstance(spec, str) else list(spec)
    return sorted({i.strip() for i in items if i.strip()})


def _excluded(row, exclude: list[str]) -> bool:
    for e in exclude:
        key, _, lvl = e.partition("@")
        if row["model_key"] == key and (not lvl or float(row["level"]) == float(lvl)):
            return True
    return False


def _kept(rows, exclude: list[str]):
    """Rows not excluded. Used when a later run replaces some of this run's sessions
    (e.g. a vendor re-run), so the replaced rows are neither scored nor paid for."""
    return [r for r in rows if not _excluded(r, exclude)] if exclude else rows


def _key(r) -> tuple:
    return (r["config_id"], r["sample_id"], r["condition"], r["level"], r["repeat"])


def reusable_judgements(conn, old_sid: str, rows) -> tuple[set, str]:
    """--judge-reuse: keys of `rows` whose judgement in score `old_sid` still applies, and the
    judge that made it. A key qualifies when old_sid judged it and its latest attempt is no
    newer than the attempts old_sid saw (a retry after that score means a new transcript)."""
    v = conn.execute("SELECT versions, run_id FROM scores WHERE score_id=?", (old_sid,)).fetchone()
    if v is None:
        raise ValueError(f"--judge-reuse: score {old_sid} not found")
    versions = json.loads(v[0])
    old_att = versions.get("attempts", 0)
    judged = {tuple(x) for x in conn.execute(
        "SELECT config_id, sample_id, condition, level, repeat FROM semantic_wer WHERE score_id=?",
        (old_sid,))}
    keys = {_key(r) for r in rows if _key(r) in judged and r["attempt"] <= old_att}
    return keys, versions.get("judge", "")


def max_attempt(conn, run_id) -> int:
    return conn.execute("SELECT COALESCE(MAX(attempt), 0) FROM results WHERE run_id=?",
                        (run_id,)).fetchone()[0]


def _full_set(rows, run_id, n: int | None) -> set[str] | None:
    """Per language, the first n sample ids in a seeded order; None = every sample."""
    if not n:
        return None
    by_lang: dict[str, set[str]] = {}
    for r in rows:
        by_lang.setdefault(_lang_of(r), set()).add(r["sample_id"])
    keep: set[str] = set()
    for ids in by_lang.values():
        order = sorted(ids, key=lambda i: (random.Random(f"{run_id}:judge-full:{i}").random(), i))
        keep.update(order[:n])
    return keep


def _judge_pick(rows, run_id, judge_levels, frac, full_n: int | None = None):
    out = []
    full_ids = _full_set([r for r in rows if r["level"] in judge_levels], run_id, full_n)
    for r in rows:
        if r["status"] != "ok":
            continue
        full = r["level"] in judge_levels and (full_ids is None or r["sample_id"] in full_ids)
        # deterministic 10% at other levels only: same samples for every model
        pick = (r["level"] not in judge_levels
                and random.Random(f"{run_id}:{r['sample_id']}").random() < frac)
        if full or pick:
            out.append(r)
    return out


def judge_cost_path(db: Path) -> Path:
    return Path(db).parent / "judge-cost.json"


def judge_status_path(db: Path, run_id: str) -> Path:
    return Path(db).parent / f"judge-status-{run_id}.json"


class JudgeStatus:
    """Live judge progress for `asr-bench watch` (the watcher cannot see spend in memory).

    state: preflight -> judging -> done | failed. usd is the evaluator's spend so far
    (Batch API spend arrives per batch round). errors maps a short failure message to a
    count. Writes are atomic (tmp + replace), throttled, and never raise."""

    def __init__(self, path: Path, run_id: str, cap: float | None, evaluator=None):
        self.path = Path(path)
        self.evaluator = evaluator
        self.batcher = None
        self._t = 0.0
        self.d = {"run_id": run_id, "score_id": None, "pid": os.getpid(), "state": "preflight",
                  "cap_usd": cap, "usd": 0.0, "model": None, "planned": None,
                  "exact_skipped": 0, "already_done": 0, "judged": 0, "failed": 0,
                  "skipped_cap": 0, "batches_sent": 0, "batches_ended": 0,
                  "batch_items_failed": 0, "errors": {}, "error": None,
                  "started_utc": datetime.now(timezone.utc).isoformat(), "utc": None}

    def note_error(self, e: BaseException) -> None:
        msg = f"{type(e).__name__}: {e}"[:160]
        errs = self.d["errors"]
        if msg in errs or len(errs) < 20:
            errs[msg] = errs.get(msg, 0) + 1
        else:
            errs["(other)"] = errs.get("(other)", 0) + 1

    def update(self, force: bool = False, **kw) -> None:
        self.d.update(kw)
        if not force and time.monotonic() - self._t < 2.0:
            return
        self._t = time.monotonic()
        try:
            if self.evaluator is not None:
                self.d["usd"] = float(self.evaluator.cost_usd())
                self.d["model"] = getattr(self.evaluator, "model", None)
            b = self.batcher
            if b is not None:
                self.d.update(batches_sent=len(b.batches), batches_ended=b.ended,
                              batch_items_failed=b.items_failed)
            self.d["utc"] = datetime.now(timezone.utc).isoformat()
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.d, indent=2, default=str), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            pass


def _is_exact(r, s: Sample) -> bool:
    """Transcript equals the reference after the plain-WER normalizer (no alternatives:
    the judge sees only the main reference)."""
    w = utterance_wer(s.reference, r["text"] or "", None, lang=s.lang)
    return w.ref_words > 0 and (w.sub + w.dele + w.ins) == 0


def plan_judge(db: Path, run_id: str, judge_levels=(1.0,), judge_sample_frac: float = 0.1,
               model: str | None = None, judge_full_n: int | None = None,
               skip_exact: bool = False, batch: bool = False,
               force_model: str | None = None, exclude=None, reuse: str | None = None) -> dict:
    """Free: how many transcripts the judge would read, and the projected USD.
    reuse: a previous score_id whose still-valid judgements are copied, not re-judged.
    English rows are priced for the vendored judge, other languages for the multilingual one,
    each on the ladder model its judge gate picked (`model` overrides the English model).
    A language with no gate pass yet is priced at the last, dearest ladder model.
    With skip_exact, exact transcripts are counted apart (they cost nothing).
    With batch, prices are the Batch API prices (50%).
    force_model: one judge model for every language, ignoring the judge gate (judge comparisons)."""
    from .judge.batch import BATCH_PRICE_FACTOR
    from .judge.semantic_wer import estimate_per_item_usd
    from .judge.vendor.semantic_wer import DEFAULT_JUDGE_MODEL
    explicit_model = model is not None or force_model is not None
    model = force_model or model or DEFAULT_JUDGE_MODEL
    factor = BATCH_PRICE_FACTOR if batch else 1.0
    conn = connect(Path(db))
    picked = _judge_pick(_kept(_rows(conn, run_id), parse_exclude(exclude)), run_id, judge_levels,
                         judge_sample_frac, judge_full_n)
    reused = 0
    if reuse:
        keys, _ = reusable_judgements(conn, reuse, picked)
        reused = len(keys)
        picked = [r for r in picked if _key(r) not in keys]
    conn.close()
    exact = 0
    if skip_exact:
        cache: dict = {}
        keep = []
        for r in picked:
            s = cache.setdefault(r["sample_id"], Sample.model_validate_json(r["manifest"]))
            if _is_exact(r, s):
                exact += 1
            else:
                keep.append(r)
        picked = keep
    per_lang = Counter(_lang_of(r) for r in picked)
    n_en = per_lang.pop("en", 0)
    n_ml = sum(per_lang.values())
    extra = {"exact_skipped": exact, "batch": batch}
    if reuse:
        extra["reused"] = reused
    if not explicit_model:
        model, why = english_model()
        if n_en:
            extra["english"] = f"{model} ({why})"
    per, source = estimate_per_item_usd(model, judge_cost_path(db), factor)
    if not picked:
        return {"model": model, "items": 0, "per_item_usd": 0.0, "projected_usd": 0.0,
                "source": "nothing left to judge", **extra}
    if not n_ml:
        return {"model": model, "items": n_en, "per_item_usd": per, "projected_usd": per * n_en,
                "source": source, **extra}
    from .judge.multilingual import cost_key, estimate_ml_per_item_usd, for_model, ladder, load_ml_config
    cfg = load_ml_config()
    picked_m = {l: force_model for l in per_lang} if force_model else ml_models(per_lang)[0]
    # a language without a gate pass yet is priced at the last (dearest) ladder model
    by_model = Counter()
    for l, n in per_lang.items():
        by_model[picked_m.get(l, ladder(cfg)[-1])] += n
    usd_ml, parts = 0.0, []
    for m, n in sorted(by_model.items()):
        ml_per, ml_source = estimate_ml_per_item_usd(judge_cost_path(db), factor, model=m)
        usd_ml += ml_per * n
        parts.append(f"{n} non-English on {m} at ${ml_per:.4f} ({ml_source})")
    usd = per * n_en + usd_ml
    extra["languages"] = {l: picked_m.get(l, f"{ladder(cfg)[-1]} (no gate pass yet)") for l in sorted(per_lang)}
    ml_model = "+".join(cost_key(for_model(cfg, m)) for m in sorted(by_model))
    return {"model": ml_model if not n_en else f"{model}+{ml_model}", "items": len(picked),
            "per_item_usd": usd / len(picked), "projected_usd": usd,
            "source": ", ".join(parts) + (f", {n_en} English at ${per:.4f} ({source})" if n_en else ""),
            **extra}


def english_model(rdir=None) -> tuple[str, str]:
    """Free. (model, why) for English rows: the first model of configs/judge.yaml
    `english.models` with a passing English gate; without one, the last model of the list
    (the vendored Pipecat judge model, used before any English gate existed)."""
    from .judge import gate
    from .judge.semantic_wer import english_judge_identity, english_ladder
    ladder = english_ladder()
    if len(ladder) == 1:
        return ladder[0], "only model configured"
    picked, _ = gate.pick_models(["en"], ladder, english_judge_identity, rdir=rdir)
    if "en" in picked:
        return picked["en"], "passed the English judge gate"
    return ladder[-1], f"no English gate pass for {', '.join(ladder[:-1])}"


def ml_models(langs) -> tuple[dict, dict]:
    """Free. ({lang: model}, {lang: why not}) for non-English languages from the model ladder
    and the stored judge-gate results."""
    from .judge import gate
    from .judge.multilingual import for_model, judge_identity, ladder, load_ml_config
    cfg = load_ml_config()
    return gate.pick_models(langs, ladder(cfg), lambda m: judge_identity(for_model(cfg, m)),
                            tuple(cfg.get("languages") or ()))


def _multilingual_evaluator(langs, with_english: bool, judge_client=None, ml_judge_client=None,
                            progress=print, force_model: str | None = None):
    """Router over multilingual judges (+ the vendored one for English rows). Each language
    gets the first model of the ladder with a stored judge-gate pass for this exact judge and
    gate data. Refuses (JudgeUnavailable), before any key is needed, when a language has none."""
    from .judge.multilingual import JudgeRouter, MultilingualJudge, for_model, load_ml_config
    from .judge.semantic_wer import JudgeUnavailable, SemanticWEREvaluator
    picked, why = ({l: force_model for l in langs}, {}) if force_model else ml_models(langs)
    if why:
        raise JudgeUnavailable("the multilingual judge is not validated for: "
                               + "; ".join(f"{l}: {w}" for l, w in sorted(why.items()))
                               + ". Score plain WER without --judge, or pass the judge gate first.")
    cfg = load_ml_config()
    judges = {m: MultilingualJudge(client=ml_judge_client, cfg=for_model(cfg, m))
              for m in sorted(set(picked.values()))}
    for l, m in sorted(picked.items()):
        progress(f"judge {l}: {m}")
    en = None
    if with_english:
        m, reason = (force_model, "forced with --judge-model") if force_model else english_model()
        progress(f"judge en: {m} ({reason})")
        en = SemanticWEREvaluator(client=judge_client, model=m)
    return JudgeRouter(en=en, by_lang={l: judges[m] for l, m in picked.items()})


def score_run(db: Path, run_id: str, judge: bool = False, judge_levels=(1.0,),
              judge_sample_frac: float = 0.1, judge_client=None,
              judge_max_usd: float | None = None, concurrency: int = 8,
              progress=print, ml_judge_client=None, judge_full_n: int | None = None,
              skip_exact: bool = False, batch: bool = False, batch_client=None,
              batch_opts: dict | None = None, force_model: str | None = None,
              exclude=None, reuse: str | None = None) -> str:
    """reuse: a previous score_id of this run; its judgements are copied for every session whose
    transcript has not changed since (no newer attempt), so only new transcripts are judged.
    exclude: model keys (optionally @level) left out of scoring entirely, for sessions a
    later run replaced; part of the score_id.
    batch: judge through the Anthropic Batch API (judge/batch.py) after the real-time
    preflight. batch_client: the client that receives the batches (tests inject a fake);
    batch_opts: BatchingClient timing (quiet_s, max_wait_s, poll_s)."""
    db = Path(db)
    evaluator = None
    judge_fp = "none"
    conn = connect(db)
    exclude = parse_exclude(exclude)
    rows = _kept(_rows(conn, run_id), exclude)
    langs = {_lang_of(r) for r in rows}
    status = JudgeStatus(judge_status_path(db, run_id), run_id, judge_max_usd) if judge else None
    if judge:
        from .judge.semantic_wer import SemanticWEREvaluator
        judged_langs = {_lang_of(r) for r in _judge_pick(rows, run_id, judge_levels,
                                                         judge_sample_frac, judge_full_n)}
        other = judged_langs - {"en"}
        try:
            if other:
                evaluator = _multilingual_evaluator(other, "en" in judged_langs,
                                                    judge_client, ml_judge_client, progress,
                                                    force_model=force_model)
            else:     # English only: the vendored judge, on the model the English gate picked
                m, reason = (force_model, "forced with --judge-model") if force_model else english_model()
                progress(f"judge en: {m} ({reason})")
                evaluator = SemanticWEREvaluator(client=judge_client, model=m)  # raises JudgeUnavailable
        except Exception as e:
            conn.close()
            status.note_error(e)
            status.update(force=True, state="failed", error=f"{type(e).__name__}: {e}"[:300])
            raise
        judge_fp = evaluator.judge_id
        status.evaluator = evaluator
    attempts = max_attempt(conn, run_id)
    norm = normalizer_key(langs)
    subset = {"levels": sorted(judge_levels), "frac": judge_sample_frac} if judge else {}
    if judge and judge_full_n:
        subset["full_n"] = judge_full_n
    if judge and skip_exact:
        subset["skip_exact"] = True
    if exclude:
        subset["exclude"] = exclude
    sid = score_id_for(run_id, judge_fp, subset, attempts, norm)
    reuse_keys: set = set()
    if judge and reuse:
        reuse_keys, old_judge = reusable_judgements(conn, reuse, rows)
        if old_judge != judge_fp:
            conn.close()
            raise ValueError(f"--judge-reuse: score {reuse} used judge {old_judge!r}, "
                             f"this score uses {judge_fp!r}; judgements are not comparable")

    async def go():
        if evaluator is not None:
            status.update(force=True, score_id=sid)
            await evaluator.preflight()          # before any row is written
            if batch:
                from .judge.batch import BatchingClient, enable_batch
                real = batch_client or _anthropic_client()

                def prog(msg):
                    progress(msg)
                    status.update(force=True)
                batcher = BatchingClient(real, progress=prog, **(batch_opts or {}))
                if enable_batch(evaluator, batcher):
                    status.batcher = batcher
                else:
                    progress("judge: no Anthropic judge to batch; running in real time")
        conn.execute("INSERT OR REPLACE INTO scores VALUES (?,?,?,?)",
                     (sid, run_id, datetime.now(timezone.utc).isoformat(),
                      canonical_json({"normalizer": norm, "judge": judge_fp,
                                      "scorer": SCORER_VERSION, "subset": subset,
                                      "attempts": attempts})))
        samples = {}
        for r in rows:
            if r["status"] != "ok":
                continue
            s = samples.setdefault(r["sample_id"], Sample.model_validate_json(r["manifest"]))
            w = utterance_wer(s.reference, r["text"] or "", s.reference_alternatives, lang=s.lang)
            conn.execute("INSERT OR REPLACE INTO wer_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (sid, r["config_id"], r["sample_id"], r["condition"], r["level"],
                          r["repeat"], w.ref_words, w.sub, w.dele, w.ins, w.wer, w.hyp_norm,
                          w.ref_norm))
            if s.lang != "en":
                for variant, (n, sub, dele, ins) in variant_counts(
                        s.reference, r["text"] or "", s.lang).items():
                    conn.execute("INSERT OR REPLACE INTO wer_variants VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                                 (sid, r["config_id"], r["sample_id"], r["condition"], r["level"],
                                  r["repeat"], variant, n, sub, dele, ins))
        conn.commit()
        if evaluator is not None:
            items = [(r, samples[r["sample_id"]])
                     for r in _judge_pick(rows, run_id, judge_levels, judge_sample_frac, judge_full_n)]
            n_all = len(items)
            if reuse_keys:
                for k in sorted(reuse_keys):
                    for row in conn.execute("SELECT * FROM semantic_wer WHERE score_id=? AND config_id=? "
                                            "AND sample_id=? AND condition=? AND level=? AND repeat=?",
                                            (reuse, *k)).fetchall():
                        conn.execute("INSERT OR REPLACE INTO semantic_wer VALUES (?,?,?,?,?,?,?,?,?,?)",
                                     (sid, *tuple(row)[1:]))
                    conn.execute("DELETE FROM semantic_wer_traces WHERE score_id=? AND config_id=? AND "
                                 "sample_id=? AND condition=? AND level=? AND repeat=?", (sid, *k))
                    conn.execute("INSERT INTO semantic_wer_traces SELECT ?, config_id, sample_id, condition, "
                                 "level, repeat, judge, trace FROM semantic_wer_traces WHERE score_id=? AND "
                                 "config_id=? AND sample_id=? AND condition=? AND level=? AND repeat=?",
                                 (sid, reuse, *k))
                conn.commit()
                items = [(r, s) for r, s in items if _key(r) not in reuse_keys]
                progress(f"judge: {len(reuse_keys)} judgements reused from score {reuse}")
            if skip_exact:
                items = _store_exact(conn, sid, evaluator, items, progress)
            status.update(force=True, state="judging", planned=n_all,
                          exact_skipped=n_all - len(items))
            # in batch mode every item is in flight at once, so one batch carries them all
            conc = max(1, len(items)) if batch else concurrency
            await _judge(conn, sid, evaluator, items, judge_max_usd, conc, progress, status)
            _record_cost(db, sid, evaluator)
            status.update(force=True, state="done")

    try:
        asyncio.run(go())
    except BaseException as e:
        if status is not None:
            status.note_error(e)
            status.update(force=True, state="failed", error=f"{type(e).__name__}: {e}"[:300])
        raise
    finally:
        conn.close()
    return sid


def _anthropic_client():
    import anthropic
    return anthropic.AsyncAnthropic(max_retries=5)


def _row_judge_id(evaluator, lang: str) -> str:
    if getattr(evaluator, "routes_by_lang", False):
        return evaluator.judge_for(lang).judge_id
    return evaluator.judge_id


def _ref_words(lang: str, reference: str, evaluator) -> int:
    """Count reference words the way the judge for that row counts them."""
    vendored = (hasattr(evaluator.judge_for(lang), "_ev") if getattr(evaluator, "routes_by_lang", False)
                else lang == "en")
    if vendored:
        from .judge.vendor.semantic_wer import count_reference_words
        return count_reference_words(reference)
    from .judge.multilingual import count_words
    return count_words(reference)


def _store_exact(conn, sid, evaluator, items, progress):
    """Exact transcripts: semantic WER 0, no judge call. Returns the items left to judge."""
    left, n = [], 0
    for r, s in items:
        if not _is_exact(r, s):
            left.append((r, s))
            continue
        key = (r["config_id"], r["sample_id"], r["condition"], r["level"], r["repeat"])
        jid = _row_judge_id(evaluator, s.lang)
        trace = {"skipped": "exact transcript: equal to the reference after the plain-WER "
                            "normalizer, so semantic WER is 0 without a judge call"}
        conn.execute("INSERT OR REPLACE INTO semantic_wer VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (sid, *key, jid, _ref_words(s.lang, s.reference, evaluator), 0, 0.0))
        conn.execute("DELETE FROM semantic_wer_traces WHERE score_id=? AND config_id=? AND sample_id=? "
                     "AND condition=? AND level=? AND repeat=?", (sid, *key))
        conn.execute("INSERT INTO semantic_wer_traces VALUES (?,?,?,?,?,?,?,?)",
                     (sid, *key, jid, json.dumps(trace)))
        n += 1
    conn.commit()
    progress(f"judge: {n} exact transcripts scored 0 without a judge call")
    return left


async def _judge(conn, sid, evaluator, items, cap, concurrency, progress, status=None):
    """Model names never reach the judge; order is shuffled [7.2]."""
    random.Random(sid).shuffle(items)
    done = {tuple(x) for x in conn.execute(
        "SELECT config_id, sample_id, condition, level, repeat FROM semantic_wer WHERE score_id=?",
        (sid,))}
    todo = [(r, s) for r, s in items
            if (r["config_id"], r["sample_id"], r["condition"], r["level"], r["repeat"]) not in done]
    sem = asyncio.Semaphore(concurrency)
    stats = {"judged": 0, "failed": 0, "skipped_cap": 0}

    def report(force=False):
        if status is not None:
            status.update(force=force, already_done=len(done), **stats)
    report(force=True)

    async def one(r, s):
        key = (r["config_id"], r["sample_id"], r["condition"], r["level"], r["repeat"])
        async with sem:
            if cap is not None and evaluator.cost_usd() >= cap:
                stats["skipped_cap"] += 1
                report()
                return
            try:
                if getattr(evaluator, "routes_by_lang", False):
                    res = await evaluator.aevaluate(s.reference, r["text"] or "", s.lang)
                else:
                    res = await evaluator.aevaluate(s.reference, r["text"] or "")
            except Exception as e:
                stats["failed"] += 1     # left unjudged; a re-run picks it up
                if status is not None:
                    status.note_error(e)
                report()
                return
        jid = res.get("judge_id", evaluator.judge_id)   # per row: en and ml rows differ
        conn.execute("INSERT OR REPLACE INTO semantic_wer VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (sid, *key, jid, res["ref_words"], res["errors"], res["wer"]))
        conn.execute("INSERT INTO semantic_wer_traces VALUES (?,?,?,?,?,?,?,?)",
                     (sid, *key, jid, json.dumps(res["trace"])))
        conn.commit()
        stats["judged"] += 1
        report()

    await asyncio.gather(*(one(r, s) for r, s in todo))
    progress(f"judge: {stats['judged']} judged, {len(done)} already done, {stats['failed']} failed, "
             f"{stats['skipped_cap']} skipped at the ${cap} cap; spent ${evaluator.cost_usd():.4f}")
    evaluator.stats = {**stats, "already_done": len(done)}
    report(force=True)


def _record_cost(db: Path, sid: str, evaluator) -> None:
    n = getattr(evaluator, "stats", {}).get("judged", 0)
    if not n:
        return
    judge_cost_path(db).write_text(json.dumps(
        {"model": evaluator.model, "score_id": sid, "items": n, "usd": evaluator.cost_usd(),
         "price_factor": _price_factor(evaluator),
         "usage": evaluator.usage(), "utc": datetime.now(timezone.utc).isoformat(),
         **({"parts": evaluator.parts()} if hasattr(evaluator, "parts") else {})},
        indent=2), encoding="utf-8")


def _price_factor(evaluator) -> float:
    """1.0 real time, 0.5 Batch API; a router reports its judges' common factor."""
    js = evaluator.judges() if getattr(evaluator, "routes_by_lang", False) else [evaluator]
    fs = {getattr(j, "price_factor", 1.0) for j in js}
    return fs.pop() if len(fs) == 1 else 1.0
