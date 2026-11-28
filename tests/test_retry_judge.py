"""retry-failed and the judge spend guards, end to end against the local mock."""
import json
import shutil
import sqlite3

import pytest

from asr_bench import retry, runner
from asr_bench.adapters.mock_server import MockBehaviour, MockServer
from asr_bench.datasets.manifest import read_manifest
from asr_bench.pipeline import loop
from asr_bench.report.aggregate import aggregate
from asr_bench.scoring import score_run


def _rc(mini_dataset, db, overrides):
    return runner.RunConfig(name="retry-test", dataset=str(mini_dataset),
                            models=["mock-batch", "mock-stream"], conditions=["native"],
                            levels=[1], drain_quiet_s=0.4, warmup=False, db=str(db),
                            mock={"delay_s": 0.05, "overrides": overrides})


def _subst(srv):
    return {"MOCK_WS": srv.ws_url, "MOCK_HTTP": srv.http_url}


@pytest.fixture(scope="module")
def failed_run(mini_dataset, tmp_path_factory):
    """A finished run where 2 of 4 samples fail on both models (429 and 500)."""
    ids = [s.id for s in read_manifest(mini_dataset / "manifest.jsonl")]
    texts = {s.id: s.reference for s in read_manifest(mini_dataset / "manifest.jsonl")}
    overrides = {ids[0]: {"outcome": "429"}, ids[1]: {"outcome": "error"}}
    db = tmp_path_factory.mktemp("retry") / "bench.sqlite"
    rc = _rc(mini_dataset, db, overrides)
    srv = MockServer(MockBehaviour(**rc.mock), texts).start()
    try:
        run_id = loop.run(runner.execute(runner.plan(rc, _subst(srv)), progress=lambda *_: None))
    finally:
        srv.stop()
    return db, run_id, texts


def test_retryable_rules():
    assert retry.is_retryable("timeout", None)
    assert retry.is_retryable("vendor_error", 429) and retry.is_retryable("vendor_error", 503)
    assert retry.is_retryable("vendor_error", None)
    assert not retry.is_retryable("vendor_error", 400)      # would fail again
    assert not retry.is_retryable("no_final_stop", None)    # harness/VAD, not the vendor
    assert not retry.is_retryable("ok", None)


def test_retry_recovers_and_keeps_first_try(failed_run, tmp_path):
    src, run_id, texts = failed_run
    db = tmp_path / "bench.sqlite"
    shutil.copy(src, db)
    before = aggregate(db, run_id, score_run(db, run_id), resamples=50)
    assert all(r["completion"] == 0.5 and r["retried"] == 0 for r in before["rows"])

    srv = MockServer(MockBehaviour(delay_s=0.05), texts).start()     # vendor healthy again
    try:
        rp = retry.plan_retry(db, run_id, _subst(srv))
        assert len(rp.items) == 4                                    # 2 samples x 2 models
        s = loop.run(retry.execute_retry(rp, progress=lambda *_: None))
    finally:
        srv.stop()
    assert sum(g["recovered"] for g in s["groups"]) == 4

    sid = score_run(db, run_id)
    assert sid != before["run"]["score_id"]                         # retries never reuse a score_id
    after = aggregate(db, run_id, sid, resamples=50)
    for r in after["rows"]:
        assert r["completion"] == 1.0 and r["first_try_completion"] == 0.5
        assert r["retried"] == 2 and r["recovered"] == 2
        assert r["attempted"] == 4                                   # one row per session, not per attempt
        assert r["pooled_wer"] == 0.0                                # mock echoes the reference
        assert r["latency"]["n"] == 4                                # level-1 retries stay in the cohort
    v = after["run"]["validity"]
    assert v["retries"] and v["retries"][0]["groups"]
    assert retry.plan_retry(db, run_id, None).items == []           # nothing left to retry


def test_retry_exclude_skips_replaced_models(failed_run):
    """Failures a later run already replaced (here: mock-batch) are not retried or paid for."""
    db, run_id, _ = failed_run
    keys = lambda rp: sorted({rp.models[i.config_id]["key"] for i in rp.items})
    assert keys(retry.plan_retry(db, run_id, None)) == ["mock-batch", "mock-stream"]
    rp = retry.plan_retry(db, run_id, None, exclude=["mock-batch"])
    assert keys(rp) == ["mock-stream"] and len(rp.items) == 2
    assert retry.plan_retry(db, run_id, None, exclude=["mock-batch@8"]).items != rp.items  # other level: kept


class _FakeClient:
    pass


def test_judge_preflight_failure_writes_nothing(failed_run, tmp_path, monkeypatch):
    import anthropic
    import httpx2
    from asr_bench.judge import semantic_wer as J
    src, run_id, _ = failed_run
    db = tmp_path / "bench.sqlite"
    shutil.copy(src, db)

    async def no_credits(self):
        resp = httpx2.Response(400, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
        raise anthropic.BadRequestError("Your credit balance is too low to access the Anthropic API.",
                                        response=resp, body=None)
    from asr_bench.judge.vendor import semantic_wer as V
    monkeypatch.setattr(V.SemanticWEREvaluator, "warm_cache", no_credits)
    with pytest.raises(J.JudgeUnavailable, match="no credits"):
        score_run(db, run_id, judge=True, judge_client=_FakeClient())
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM semantic_wer").fetchone()[0] == 0


def test_judge_cap_stops_and_cost_is_recorded(failed_run, tmp_path, monkeypatch):
    from asr_bench.judge import semantic_wer as J
    from asr_bench.scoring import judge_cost_path, plan_judge
    src, run_id, _ = failed_run
    db = tmp_path / "bench.sqlite"
    shutil.copy(src, db)

    async def ok(self):
        return None

    async def fake_eval(self, reference, hypothesis):
        self._ev.usage["output_tokens"] += 1000          # $0.01 per item at $10/M
        return {"ref_words": len(reference.split()), "errors": 0, "wer": 0.0, "trace": {}}
    monkeypatch.setattr(J.SemanticWEREvaluator, "preflight", ok)
    monkeypatch.setattr(J.SemanticWEREvaluator, "aevaluate", fake_eval)

    jp = plan_judge(db, run_id)
    assert jp["items"] == 4 and "not yet measured" in jp["source"]   # 2 ok samples x 2 models
    score_run(db, run_id, judge=True, judge_client=_FakeClient(), judge_max_usd=0.02,
              concurrency=1, progress=lambda *_: None)
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM semantic_wer").fetchone()[0] == 2   # cap after 2
    m = json.loads(judge_cost_path(db).read_text())
    assert m["items"] == 2 and abs(m["usd"] - 0.02) < 1e-9
    assert "measured on 2 items" in plan_judge(db, run_id)["source"]


def test_exclude_leaves_replaced_sessions_out(failed_run, tmp_path):
    """--exclude: sessions a later run replaced are neither scored nor projected for the judge."""
    from asr_bench.scoring import parse_exclude, plan_judge
    src, run_id, _ = failed_run
    db = tmp_path / "bench.sqlite"
    shutil.copy(src, db)
    assert parse_exclude(" mock-stream@1 ,mock-batch,") == ["mock-batch", "mock-stream@1"]
    assert plan_judge(db, run_id)["items"] == 4
    assert plan_judge(db, run_id, exclude="mock-stream")["items"] == 2
    assert plan_judge(db, run_id, exclude="mock-stream@1")["items"] == 2
    assert plan_judge(db, run_id, exclude="mock-stream@8")["items"] == 4      # other level: kept
    all_id = score_run(db, run_id)
    ex_id = score_run(db, run_id, exclude="mock-stream")
    assert all_id != ex_id                                                     # part of the score_id
    conn = sqlite3.connect(db)
    keys = {r[0] for r in conn.execute(
        "SELECT json_extract(mc.config,'$.key') FROM wer_metrics w "
        "JOIN model_configs mc ON mc.config_id=w.config_id WHERE w.score_id=?", (ex_id,))}
    assert keys == {"mock-batch"}


def test_judge_reuse_after_retry_judges_only_new_transcripts(failed_run, tmp_path, monkeypatch):
    """--judge-reuse: after retry-failed, unchanged transcripts keep their judgement (copied
    from the earlier score); only the retried sessions reach the judge."""
    from asr_bench.judge import semantic_wer as J
    from asr_bench.scoring import plan_judge
    src, run_id, texts = failed_run
    db = tmp_path / "bench.sqlite"
    shutil.copy(src, db)
    seen = []

    async def ok(self):
        return None

    async def fake_eval(self, reference, hypothesis):
        seen.append(reference)
        return {"ref_words": len(reference.split()), "errors": 1, "wer": 0.1, "trace": {"n": len(seen)}}
    monkeypatch.setattr(J.SemanticWEREvaluator, "preflight", ok)
    monkeypatch.setattr(J.SemanticWEREvaluator, "aevaluate", fake_eval)
    old = score_run(db, run_id, judge=True, judge_client=_FakeClient(), progress=lambda *_: None)
    assert len(seen) == 4                                            # 2 ok samples x 2 models

    srv = MockServer(MockBehaviour(delay_s=0.05), texts).start()
    try:
        loop.run(retry.execute_retry(retry.plan_retry(db, run_id, _subst(srv)), progress=lambda *_: None))
    finally:
        srv.stop()
    jp = plan_judge(db, run_id, reuse=old)
    assert jp["reused"] == 4 and jp["items"] == 4                    # only the 4 retried sessions
    seen.clear()
    new = score_run(db, run_id, judge=True, judge_client=_FakeClient(), reuse=old,
                    progress=lambda *_: None)
    assert new != old and len(seen) == 4
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM semantic_wer WHERE score_id=?", (new,)).fetchone()[0] == 8
    assert conn.execute("SELECT COUNT(*) FROM semantic_wer_traces WHERE score_id=?", (new,)).fetchone()[0] == 8
    assert plan_judge(db, run_id, reuse=new)["items"] == 0           # nothing left to judge
    with pytest.raises(ValueError, match="not found"):
        plan_judge(db, run_id, reuse="nope")
