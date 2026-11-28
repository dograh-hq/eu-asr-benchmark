"""asr-bench command line."""
from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)
dataset_app = typer.Typer(no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")


def _env():
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()


@app.callback()
def _load_env():
    """Load .env for every command (run, score --judge, netcheck, ...), not just run."""
    _env()


@dataset_app.command("import")
def dataset_import(config: Path, out: Path = typer.Option(None), limit: int = typer.Option(None)):
    """Import a dataset: manifest, audio conditions, padding, VAD labels, hash."""
    from .datasets.importer import DatasetConfig, import_dataset
    cfg = DatasetConfig.load(config)
    out = out or Path("data") / (cfg["name"] + (f"-{limit}" if limit else ""))
    info = import_dataset(cfg, out, limit=limit)
    typer.echo(f"{info['n']} samples -> {out}  hash {info['hash'][:12]}  "
               f"multi-segment {len(info['multi_segment'])}  unusable {len(info['latency_unusable'])}")


def _mock_from(rc, texts):
    from .adapters.mock_server import MockBehaviour, MockProcess
    if not rc.mock:
        return None, {}
    srv = MockProcess(MockBehaviour(**rc.mock), texts)
    return srv, {"MOCK_WS": srv.ws_url, "MOCK_HTTP": srv.http_url}


@app.command()
def run(config: Path, yes: bool = typer.Option(False, "--yes", help="approve projected spend")):
    """Run a benchmark. Prints projected cost; spends nothing without --yes."""
    from . import runner
    from .pipeline import loop
    try:
        _env()
    except ImportError:
        pass
    rc = runner.RunConfig.load_file(config)
    texts = runner.texts_for(rc)
    srv, subst = _mock_from(rc, texts)
    ctrl_srv, ctrl_subst = _control_from(rc, texts)
    p = runner.plan(rc, subst, ctrl_subst)
    usd = "UNKNOWN (a model has no price)" if p.projected_usd is None else f"${p.projected_usd:.4f}"
    typer.echo(f"{rc.name}: {len(p.samples)} samples x {len(p.models)} models x "
               f"{len(rc.conditions)} conditions x levels {rc.levels} x {rc.repeats} repeats")
    for lv, o in sorted(rc.level_overrides.items()):
        typer.echo(f"  level {lv:g} narrowed: conditions {rc.level_conditions(lv)}"
                   + (f", {o.per_lang} sentences per language" if o.per_lang else ""))
    if p.languages != ["en"]:
        per = {l: sum(1 for s in p.samples if s.lang == l) for l in p.languages}
        typer.echo("languages: " + ", ".join(f"{l} {n}" for l, n in per.items())
                   + f"; {len(p.units)} model x language units")
    for u in p.unsupported or []:
        typer.echo(f"  N/A  {u['model']} does not support '{u['lang']}' ({u['samples']} samples skipped)")
    lanes = [(u.model, c, u.samples) for u in p.units for c in rc.conditions]
    typer.echo("sessions in flight on this machine: "
               + ", ".join(f"level {lv:g} {runner.level_concurrency(rc, lanes, lv)}"
                           + (" (mean, Poisson)" if lv > 1 and not rc.parallel_models else "")
                           for lv in rc.levels)
               + (" + control" if p.control else "")
               + ("; parallel_models: level N = N per model, models side by side"
                  if rc.parallel_models else ""))
    typer.echo(f"billed audio {p.audio_minutes:.1f} min, projected cost {usd}, cap ${rc.max_usd}")
    paid = p.projected_usd is None or p.projected_usd > 0
    if paid and not yes:
        typer.echo("Not started: this run costs money. Re-run with --yes to approve.")
        raise typer.Exit(2)
    if p.projected_usd is not None and rc.max_usd and p.projected_usd > rc.max_usd:
        typer.echo("Not started: projection exceeds max_usd.")
        raise typer.Exit(2)
    try:
        run_id = loop.run(runner.execute(p))
    finally:
        for s in (srv, ctrl_srv):
            if s is not None:
                s.stop()
    typer.echo(f"run_id {run_id}")


def _control_from(rc, texts):
    """The control vendor gets its own clean mock, so injected mock faults never reach it."""
    from .adapters.mock_server import MockBehaviour, MockProcess
    if rc.control is None or rc.control.share <= 0:
        return None, None
    srv = MockProcess(MockBehaviour(**(rc.control.mock or {})), texts)
    return srv, {"MOCK_WS": srv.ws_url, "MOCK_HTTP": srv.http_url}


def _echo_attribution(db: Path, run_id: str) -> None:
    from . import attribution
    from .storage import connect
    conn = connect(db)
    row = conn.execute("SELECT run_config FROM runs WHERE run_id=?", (run_id,)).fetchone()
    conn.close()
    if row is None or not attribution.available(row[0]):
        typer.echo("attribution: not available (run recorded before failure attribution)")
        return
    s = attribution.write(db, run_id)
    labels = ", ".join(f"{k} {v}" for k, v in s["by_label"].items())
    c = s["control"]
    typer.echo(f"attribution: {s['failed']} of {s['sessions']} sessions failed ({labels}); "
               f"control {c['failed']}/{c['sessions']} failed; "
               + ("valid" if s["valid"] else "RUN INVALID: " + "; ".join(s["reasons"])))


@app.command()
def attribute(run_id: str, db: Path = Path("results/bench.sqlite")):
    """Label every failed session vendor / harness_or_network / bad_clip / unknown."""
    _echo_attribution(db, run_id)


@app.command()
def calibrate(config: Path = Path("configs/runs/calibrate.yaml")):
    """Measure harness overhead against the mock server [D27]."""
    from .report.calibrate import calibrate as cal
    from .pipeline import loop
    res = loop.run(cal(config))
    typer.echo(json.dumps(res, indent=2))
    raise typer.Exit(0 if res["pass"] else 1)


@app.command()
def score(run_id: str, db: Path = Path("results/bench.sqlite"),
          judge: bool = typer.Option(False, help="also run the semantic-WER judge (paid)"),
          judge_levels: str = typer.Option("1", help="levels judged in full"),
          judge_sample_frac: float = typer.Option(0.1, help="fraction judged at other levels"),
          judge_max_usd: float = typer.Option(5.0, help="stop judging once spend reaches this"),
          concurrency: int = typer.Option(8, help="judge requests in flight (real-time mode)"),
          judge_sentences: int = typer.Option(0, help="judge only this many sentences per language at "
                                                     "--judge-levels (seeded, same for every model); 0 = all"),
          skip_exact: bool = typer.Option(True, help="score exact transcripts 0 without a judge call"),
          batch: bool | None = typer.Option(None, help="judge through the Batch API at half price "
                                                "(default: batch_api in configs/judge.yaml)"),
          judge_model: str = typer.Option(None, "--judge-model", help="one judge model for every "
                                          "language, ignoring the judge gate (for judge comparisons)"),
          exclude: str = typer.Option(None, "--exclude", help="model keys left out of scoring, "
                                      "each optionally @level, comma-separated (sessions a later "
                                      "run replaced), e.g. gladia-solaria1-eu,speechmatics-enhanced-eu@8"),
          judge_reuse: str = typer.Option(None, "--judge-reuse", help="score_id of an earlier score of "
                                          "this run: copy its judgements for unchanged transcripts "
                                          "(e.g. after retry-failed) and judge only the new ones"),
          yes: bool = typer.Option(False, "--yes", help="approve projected judge spend")):
    """Score a run: plain WER (free) + semantic WER with --judge (paid, needs --yes)."""
    from .judge.semantic_wer import load_judge_config
    from .scoring import plan_judge, score_run
    levels = [float(x) for x in judge_levels.split(",")]
    if batch is None:
        batch = bool(load_judge_config().get("batch_api", False))
    full_n = judge_sentences or None
    if judge:
        jp = plan_judge(db, run_id, levels, judge_sample_frac, judge_full_n=full_n,
                        skip_exact=skip_exact, batch=batch, force_model=judge_model,
                        exclude=exclude, reuse=judge_reuse)
        typer.echo(f"judge {jp['model']}{' (Batch API)' if batch else ''}: {jp['items']} transcripts x "
                   f"${jp['per_item_usd']:.4f} = ${jp['projected_usd']:.2f} projected ({jp['source']}), "
                   f"cap ${judge_max_usd}"
                   + (f"; {jp['exact_skipped']} exact transcripts scored 0 for free" if skip_exact else "")
                   + (f"; {jp['reused']} judgements reused from {judge_reuse}" if judge_reuse else ""))
        if batch:
            typer.echo("Batch API: results usually come back within 1 hour, at most 24 hours per round. "
                       "The English judge needs 2 to 3 rounds. Spend arrives per round, so the cap "
                       "is checked between rounds; the projection above is the guard.")
        if not yes:
            typer.echo("Not started: the judge costs money. Re-run with --yes to approve, "
                       "or drop --judge for plain WER (free).")
            raise typer.Exit(2)
        if jp["projected_usd"] > judge_max_usd:
            typer.echo(f"Not started: projection exceeds --judge-max-usd {judge_max_usd}. Raise the "
                       "cap or narrow --judge-levels / --judge-sample-frac.")
            raise typer.Exit(2)
    from .judge.semantic_wer import JudgeUnavailable
    try:
        sid = score_run(db, run_id, judge=judge, judge_levels=levels,
                        judge_sample_frac=judge_sample_frac, judge_max_usd=judge_max_usd,
                        concurrency=concurrency, progress=typer.echo, judge_full_n=full_n,
                        skip_exact=skip_exact, batch=batch, force_model=judge_model,
                        exclude=exclude, reuse=judge_reuse)
    except JudgeUnavailable as e:
        typer.echo(f"Judge unavailable, nothing written: {e}")
        raise typer.Exit(3)
    typer.echo(f"score_id {sid}")
    _echo_attribution(db, run_id)


@app.command("judge-gate")
def judge_gate(lang: list[str] = typer.Option(None, "--lang", help="language code; repeat or comma-separate "
                                              "(en gates the vendored English judge)"),
               all_langs: bool = typer.Option(False, "--all", help="every language in multilingual.languages"),
               model: str = typer.Option(None, "--model", help="gate only this model (default: the model "
                                                              "ladder in configs/judge.yaml, cheapest first)"),
               escalate: bool = typer.Option(True, help="re-run languages that fail on the next, dearer "
                                                       "ladder model"),
               max_usd: float = typer.Option(10.0, help="refuse above this worst-case projection; stop judging at it"),
               concurrency: int = typer.Option(8, help="judge requests in flight (real-time mode)"),
               batch: bool | None = typer.Option(None, help="use the Batch API at half price "
                                                     "(default: batch_api in configs/judge.yaml)"),
               yes: bool = typer.Option(False, "--yes", help="approve projected judge spend")):
    """Validate the judge per language on data/judge_gate (paid, needs --yes). Runs the
    cheapest ladder model first; a language that fails moves to the next model."""
    from .judge import gate
    from .judge.batch import BATCH_PRICE_FACTOR
    from .judge.multilingual import (JudgeRouter, MultilingualJudge, estimate_ml_per_item_usd,
                                     for_model, ladder, load_ml_config)
    from .judge.semantic_wer import (JudgeUnavailable, SemanticWEREvaluator, english_ladder,
                                     estimate_per_item_usd, load_judge_config)
    import asyncio

    cfg = load_ml_config()
    langs = list(cfg.get("languages") or []) if all_langs else         [x.strip() for v in (lang or []) for x in v.split(",") if x.strip()]
    if not langs:
        typer.echo("Name languages with --lang de (repeatable) or --all.")
        raise typer.Exit(1)
    prices = load_judge_config()["prices"]
    if model and model not in prices:
        typer.echo(f"No price for {model} in configs/judge.yaml.")
        raise typer.Exit(1)
    if batch is None:
        batch = bool(load_judge_config().get("batch_api", False))
    factor = BATCH_PRICE_FACTOR if batch else 1.0

    def models_for(l):                     # the ladder this language climbs
        if model:
            return [model]
        lad = english_ladder() if l == "en" else ladder(cfg)
        return lad if escalate else lad[:1]

    def per_item(l, m):
        return (estimate_per_item_usd(m, None, factor) if l == "en"
                else estimate_ml_per_item_usd(None, factor, model=m))[0]

    items = gate.plan_gate(langs, 0.0)["items"]
    missing = [l for l, n in items.items() if not n]
    if missing:
        typer.echo(f"No gate data for {', '.join(missing)}: run python scripts/gen_judge_gate.py {' '.join(missing)}")
        raise typer.Exit(1)
    first = sum(items[l] * per_item(l, models_for(l)[0]) for l in langs)
    worst = sum(items[l] * per_item(l, m) for l in langs for m in models_for(l))
    for l in langs:
        typer.echo(f"  {l}: {items[l]} pairs on " + ", then ".join(
            f"{m} (${items[l] * per_item(l, m):.2f})" for m in models_for(l)))
    typer.echo(f"projected ${first:.2f} if every language passes on its first model; "
               f"${worst:.2f} if every language needs every model"
               f"{' (Batch API)' if batch else ''}. Estimates from configs/judge.yaml. Cap ${max_usd}")
    if not yes:
        typer.echo("Not started: the judge gate costs money. Re-run with --yes to approve.")
        raise typer.Exit(2)
    if worst > max_usd:
        typer.echo(f"Not started: the worst-case projection exceeds --max-usd {max_usd}.")
        raise typer.Exit(2)

    final: dict = {}
    spent = 0.0

    async def run_round(m, ls):
        nonlocal spent
        ml_ls = [l for l in ls if l != "en"]
        router = JudgeRouter(ml=MultilingualJudge(cfg=for_model(cfg, m)) if ml_ls else None,
                             en=SemanticWEREvaluator(model=m) if "en" in ls else None)
        await router.preflight()
        cap = max_usd - spent
        try:
            if batch:     # every language in flight at once: one batch round per model
                from .judge.batch import BatchingClient, enable_batch
                import anthropic
                enable_batch(router, BatchingClient(anthropic.AsyncAnthropic(max_retries=5),
                                                    progress=typer.echo))
                rs = await asyncio.gather(*(
                    gate.run_gate(router, l, concurrency=100_000, max_usd=cap, progress=typer.echo, model=m)
                    for l in ls))
            else:
                rs = [await gate.run_gate(router, l, concurrency=concurrency, max_usd=cap,
                                          progress=typer.echo, model=m) for l in ls]
        finally:
            spent += router.cost_usd()
        for r in rs:
            final.setdefault(r["lang"], []).append((m, r["passed"]))

    async def go():
        pending = list(langs)
        step = 0
        while pending:
            todo = {l: models_for(l)[step] for l in pending if step < len(models_for(l))}
            if not todo:
                break
            for m in sorted(set(todo.values())):
                await run_round(m, [l for l, mm in todo.items() if mm == m])
            pending = [l for l in todo if not final[l][-1][1]]
            if pending and any(step + 1 < len(models_for(l)) for l in pending):
                typer.echo(f"escalating {', '.join(pending)} to the next model")
            step += 1

    try:
        asyncio.run(go())
    except JudgeUnavailable as e:
        typer.echo(f"Judge unavailable: {e}")
        raise typer.Exit(3)
    passed = {l: tries[-1][0] for l, tries in final.items() if tries[-1][1]}
    failed = [l for l in langs if l not in passed]
    typer.echo(f"spent ${spent:.4f}; scoring will use: "
               + (", ".join(f"{l} {m}" for l, m in passed.items()) or "none")
               + "; failed on every model tried: " + (", ".join(failed) or "none"))
    raise typer.Exit(0 if not failed else 1)


@app.command("retry-failed")
def retry_failed(run_id: str, db: Path = Path("results/bench.sqlite"),
                 yes: bool = typer.Option(False, "--yes", help="approve projected spend"),
                 exclude: str = typer.Option(None, "--exclude",
                                             help="model[@level],... whose failures are not retried")):
    """Re-send a finished run's failed sessions (timeouts, 5xx, 429, drops) as new attempts."""
    from . import retry, runner
    from .pipeline import loop
    from .storage import connect
    conn = connect(db)
    row = conn.execute("SELECT run_config FROM runs WHERE run_id=?", (run_id,)).fetchone()
    conn.close()
    if row is None:
        typer.echo(f"run {run_id} not found in {db}")
        raise typer.Exit(1)
    rc = runner.RunConfig.model_validate(json.loads(row[0]))
    srv, subst = _mock_from(rc, runner.texts_for(rc))
    try:
        from .scoring import parse_exclude
        rp = retry.plan_retry(db, run_id, subst, exclude=parse_exclude(exclude))
        if not rp.items:
            typer.echo("Nothing to retry: no retryable failures in this run.")
            return
        by = {}
        for i in rp.items:
            k = (rp.models[i.config_id]["key"], i.condition, i.level)
            by[k] = by.get(k, 0) + 1
        for (m, c, lv), n in sorted(by.items()):
            typer.echo(f"  {m:<32} {c:<6} level {lv:<4g} {n} failed sessions")
        usd = "UNKNOWN (a model has no price)" if rp.projected_usd is None else f"${rp.projected_usd:.4f}"
        typer.echo(f"retry {len(rp.items)} sessions, {rp.audio_minutes:.1f} min audio, projected {usd}; "
                   f"run spent ${rp.spent_usd:.4f} of cap ${rc.max_usd}")
        paid = rp.projected_usd is None or rp.projected_usd > 0
        if paid and not yes:
            typer.echo("Not started: this retry costs money. Re-run with --yes to approve.")
            raise typer.Exit(2)
        s = loop.run(retry.execute_retry(rp, progress=typer.echo))
        rec = sum(g["recovered"] for g in s["groups"])
        typer.echo(f"recovered {rec} of {len(rp.items)}; valid={s['valid']}"
                   f"{'; STOPPED at max_usd' if s['budget_stop'] else ''}. "
                   f"Re-run score/report: retries create a new score_id.")
    finally:
        if srv is not None:
            srv.stop()


@app.command()
def report(run_id: str, db: Path = Path("results/bench.sqlite"), score_id: str = typer.Option(None),
           out: Path = typer.Option(None)):
    """Write the self-contained HTML report plus CSV/JSON."""
    from .report.html import write_report
    path = write_report(db, run_id, score_id, out)
    typer.echo(str(path))


@app.command()
def verify(run_id: str, db: Path = Path("results/bench.sqlite"), score_id: str = typer.Option(None)):
    """Recompute the report tables from SQLite and diff against the saved JSON [D14]."""
    from .report.verify import verify as v
    diffs = v(db, run_id, score_id)
    typer.echo("verify: 0 differences" if not diffs else "\n".join(diffs))
    raise typer.Exit(0 if not diffs else 1)


@app.command()
def netcheck(models: str):
    """TCP/TLS baseline to each model endpoint (comma-separated model keys)."""
    from . import runner
    from .pipeline import loop

    async def go():
        out = {}
        for k in models.split(","):
            m = runner.load_model_config(k)
            url = runner.endpoint_url(m)
            out[k] = await runner.netcheck(url) if url else {"error": "no url"}
        return out
    typer.echo(json.dumps(loop.run(go()), indent=2))


@app.command()
def watch(config: Path = typer.Option(None, "--config", help="run config (name, db, max_usd come from it)"),
          name: str = typer.Option(None, "--name", help="follow the newest run with this config name"),
          run_id: str = typer.Option(None, "--run-id", help="follow exactly this run"),
          db: Path = typer.Option(None, "--db", help="results DB (default: the config's db)"),
          poll_s: float = typer.Option(60.0, "--poll-s", help="seconds between polls"),
          once: bool = typer.Option(False, "--once", help="one poll; print the message, send nothing"),
          dry_run: bool = typer.Option(False, "--dry-run", help="never send to Telegram; print instead"),
          new_only: bool = typer.Option(False, "--new-only", help="ignore runs already in the DB; "
                                        "wait for the next one (start the watcher before the run)"),
          judge: bool = typer.Option(True, "--judge/--no-judge", help="after the run, follow its "
                                     "`score --judge` step (judge spend, errors) before exiting"),
          log: Path = typer.Option(None, "--log", help="alert log (default results/watch-<name>.log)"),
          test_telegram: bool = typer.Option(False, "--test-telegram",
                                             help="send one test message and exit"),
          budget_usd: float = typer.Option(130.47, help="overall budget: vendors + judge + judge gate"),
          consecutive: int = typer.Option(5, help="alert after this many consecutive errors"),
          error_rate: float = typer.Option(0.10, help="alert above this error share in the window"),
          window: int = typer.Option(50, help="rolling window, sessions per vendor"),
          burst_429: int = typer.Option(5, help="alert at this many 429s within --burst-min"),
          burst_min: float = typer.Option(10.0),
          stall_min: float = typer.Option(15.0, help="alert when no session finished for this long"),
          disk_gb: float = typer.Option(2.0, help="alert when free disk is below this"),
          lag_ms: float = typer.Option(50.0, help="alert when median loop lag exceeds this"),
          realert_min: float = typer.Option(30.0, help="repeat an ongoing problem at most this often"),
          digest_h: float = typer.Option(2.0, help="hours between status digests"),
          score_wait_h: float = typer.Option(24.0, help="after the run, wait this long for scoring")):
    """Watch a run (and then its judge step) for vendor errors and spend; alert on Telegram.

    Read-only: never writes the DB, never stops the run or the machine. Telegram needs
    TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env; without them alerts go to the log only."""
    import time

    import yaml
    from . import watch as W
    cfg_name = None
    if config is not None:
        rc = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
        cfg_name = rc.get("name")
        if db is None and rc.get("db"):
            db = Path(rc["db"]) if Path(rc["db"]).is_absolute() else W.ROOT / rc["db"]
    name = name or cfg_name
    db = db or W.ROOT / "results" / "bench.sqlite"
    log = log or Path(db).parent / f"watch-{name or run_id or 'run'}.log"
    notifier = W.Notifier(log, dry_run=dry_run or once)
    if test_telegram:
        if not notifier.telegram:
            typer.echo("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set (or --dry-run): nothing sent.")
            raise typer.Exit(1)
        ok = notifier.send(f"[asr-bench watch] test message from {W.socket_host()}: Telegram works.")
        typer.echo("sent" if ok else "send failed (see the log)")
        raise typer.Exit(0 if ok else 1)
    if not (name or run_id):
        typer.echo("Give --config, --name or --run-id.")
        raise typer.Exit(2)
    th = W.Thresholds(consecutive=consecutive, error_rate=error_rate, window=window,
                      burst_429=burst_429, burst_min=burst_min, stall_min=stall_min,
                      disk_gb=disk_gb, lag_ms=lag_ms, realert_min=realert_min, digest_h=digest_h,
                      budget_usd=budget_usd, score_wait_h=score_wait_h,
                      window_min_n=min(20, window))
    w = W.Watcher(db, name=name, run_id=run_id, th=th,
                  config_path=str(config) if config else None, new_only=new_only, once=once,
                  follow_judge=judge)
    if once:
        msgs = w.poll()
        for n in w.notes:
            typer.echo(n)
        if w.run_id and not any("START" in m for m in msgs):
            msgs.insert(0, w._header("STATUS") + "\n" + w.status_text(time.time()))
        for m in msgs:
            typer.echo(m)
            typer.echo("")
        if not msgs:
            typer.echo("nothing to report (no run found yet)")
        return
    W.watch_loop(w, notifier, poll_s=poll_s)


if __name__ == "__main__":
    app()
