"""Batch API judging, the pass-1 judge sample, exact-transcript skipping and the
pass-2 level override. No network: the Batch API is a fake that answers each request
with the same fake model the real-time tests use."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from asr_bench.judge import multilingual as ML
from asr_bench.judge.batch import BATCH_PRICE_FACTOR, BatchingClient, BatchItemFailed, _plain

from test_judge_ml import DE, FR, FakeClient, _make_run, _pass, gate_dir, judge_with  # noqa: F401


class FakeBatches:
    """messages.batches of a fake client: answers every request with `inner` (a FakeMessages),
    returns results in reverse order, and fails the custom_ids listed in `fail`."""

    def __init__(self, inner, fail=()):
        self.inner, self.fail, self.sent, self._res = inner, set(fail), [], {}

    async def create(self, requests):
        bid = f"b{len(self.sent)}"
        self.sent.append(requests)
        out = []
        for r in requests:
            if r["custom_id"] in self.fail:
                res = SimpleNamespace(type="errored", error=SimpleNamespace(type="api_error"))
            else:
                res = SimpleNamespace(type="succeeded", message=await self.inner.create(**r["params"]))
            out.append(SimpleNamespace(custom_id=r["custom_id"], result=res))
        self._res[bid] = list(reversed(out))
        return SimpleNamespace(id=bid, processing_status="in_progress")

    async def retrieve(self, bid):
        return SimpleNamespace(id=bid, processing_status="ended")

    async def results(self, bid):
        async def gen():
            for e in self._res[bid]:
                yield e
        return gen()


def fake_batch_client(answer=lambda u, kw: '{"errors": []}', fail=()):
    real = FakeClient(answer)
    return SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(real.messages, fail)))


FAST = {"quiet_s": 0.05, "max_wait_s": 1.0, "poll_s": 0.01}


def test_one_batch_and_results_matched_by_custom_id():
    client = fake_batch_client(lambda u, kw: u)          # echo the request text
    bc = BatchingClient(client, progress=lambda *_: None, **FAST)

    async def go():
        return await asyncio.gather(*(
            bc.messages.create(model="m", max_tokens=10, messages=[{"role": "user", "content": f"q{i}"}])
            for i in range(5)))
    msgs = asyncio.run(go())
    assert [m.content[0].text for m in msgs] == [f"q{i}" for i in range(5)]
    assert len(client.messages.batches.sent) == 1 and len(client.messages.batches.sent[0]) == 5


def test_failed_request_raises_for_its_caller_only():
    client = fake_batch_client(fail={"j1"})
    bc = BatchingClient(client, progress=lambda *_: None, **FAST)

    async def go():
        return await asyncio.gather(*(
            bc.messages.create(model="m", max_tokens=10, messages=[{"role": "user", "content": "x"}])
            for _ in range(3)), return_exceptions=True)
    out = asyncio.run(go())
    assert isinstance(out[1], BatchItemFailed)
    assert not isinstance(out[0], Exception) and not isinstance(out[2], Exception)


def test_batch_refuses_warmup_requests():
    bc = BatchingClient(fake_batch_client(), progress=lambda *_: None, **FAST)
    with pytest.raises(ValueError):
        asyncio.run(bc.messages.create(model="m", max_tokens=0, messages=[]))


def test_sdk_objects_become_plain_json():
    class Block(BaseModel):
        type: str
        text: str | None = None
    p = _plain({"messages": [{"role": "assistant", "content": [Block(type="text", text="hi"), Block(type="x")]}]})
    assert p == {"messages": [{"role": "assistant", "content": [{"type": "text", "text": "hi"}, {"type": "x"}]}]}
    json.dumps(p)


def test_batch_halves_projected_and_recorded_cost():
    full, _ = ML.estimate_ml_per_item_usd()
    half, src = ML.estimate_ml_per_item_usd(None, BATCH_PRICE_FACTOR)
    assert half == pytest.approx(full * 0.5) and "Batch API" in src


EXACT = ("de", "Der Hund schläft im Garten.", "der hund schläft im garten")
DE_ERR = ("de", "Anna sagt, dass 47 Bürostühle im Lager sind.", "anna sagt das 47 bürostühle im lager sind")
FR_ERR = ("fr", "Claire vend 35 chaises au marché.", "claire vend 35 chaise au marché")


def test_score_run_batch_and_exact_skip(tmp_path, gate_dir):  # noqa: F811
    from asr_bench.scoring import plan_judge, score_run
    from asr_bench.storage import connect
    db = tmp_path / "b.sqlite"
    _make_run(db, [DE_ERR, FR_ERR, EXACT])
    jid = judge_with().judge_id
    _pass("de", jid, gate_dir)
    _pass("fr", jid, gate_dir)
    plan = plan_judge(db, "r1", skip_exact=True, batch=True)
    assert plan["items"] == 2 and plan["exact_skipped"] == 1 and plan["batch"] is True

    realtime, batch = FakeClient(), fake_batch_client()
    sid = score_run(db, "r1", judge=True, ml_judge_client=realtime, batch=True, batch_client=batch,
                    batch_opts=FAST, skip_exact=True, progress=lambda *_: None)
    # preflight (max_tokens=0) went real time; every judged pair went in one batch
    assert [c["max_tokens"] for c in realtime.messages.calls] == [0]
    (sent,) = batch.messages.batches.sent
    assert len(sent) == 2
    conn = connect(db)
    rows = dict(conn.execute("SELECT sample_id, errors FROM semantic_wer WHERE score_id=?", (sid,)).fetchall())
    (trace,) = conn.execute("SELECT trace FROM semantic_wer_traces WHERE score_id=? AND sample_id='s2'",
                            (sid,)).fetchone()
    (versions,) = conn.execute("SELECT versions FROM scores WHERE score_id=?", (sid,)).fetchone()
    conn.close()
    assert rows == {"s0": 0, "s1": 0, "s2": 0}
    assert "exact transcript" in json.loads(trace)["skipped"]
    assert json.loads(versions)["subset"]["skip_exact"] is True
    cost = json.loads((db.parent / "judge-cost.json").read_text())
    assert cost["price_factor"] == BATCH_PRICE_FACTOR


def test_judge_full_n_takes_the_same_sentences_per_language():
    from asr_bench.scoring import _judge_pick
    rows = []
    for lang in ("de", "fr"):
        for i in range(10):
            for cfg in ("c1", "c2"):
                for cond in ("native", "twilio-eu"):
                    rows.append({"status": "ok", "level": 1.0, "sample_id": f"{lang}{i}", "config_id": cfg,
                                 "condition": cond,
                                 "manifest": json.dumps({"id": f"{lang}{i}", "audio": {}, "sample_rate": {},
                                                         "original_sample_rate": 16000, "duration_s": 1.0,
                                                         "pad_s": 0.0, "reference": "x", "languages": [lang]})})
    picked = _judge_pick(rows, "r1", (1.0,), 0.0, full_n=3)
    by = {}
    for r in picked:
        by.setdefault((r["config_id"], r["condition"]), set()).add(r["sample_id"])
    sets = list(by.values())
    assert all(s == sets[0] for s in sets)                          # same sentences everywhere
    assert sorted(x[:2] for x in sets[0]) == ["de"] * 3 + ["fr"] * 3   # 3 per language
    assert len(_judge_pick(rows, "r1", (1.0,), 0.0)) == len(rows)       # default: every row


def test_level_override_narrows_pass_2():
    from asr_bench.datasets.manifest import Sample
    from asr_bench.runner import RunConfig, level_samples
    rc = RunConfig(name="x", dataset="d", models=[], conditions=["native", "twilio-eu"], levels=[1, 8],
                   level_overrides={8: {"conditions": ["twilio-eu"], "per_lang": 2}})
    assert rc.level_conditions(1) == ["native", "twilio-eu"]
    assert rc.level_conditions(8) == ["twilio-eu"]
    assert rc.level_per_lang(1) is None and rc.level_per_lang(8) == 2
    ss = [Sample(id=f"{l}{i}", audio={}, sample_rate={}, original_sample_rate=16000, duration_s=1.0,
                 pad_s=0.0, reference="x", languages=[l]) for l in ("de", "fr") for i in range(5)]
    sub = level_samples(ss, 2, 1234)
    assert sorted(s.lang for s in sub) == ["de", "de", "fr", "fr"]
    assert level_samples(ss, 2, 1234) == sub and level_samples(ss, None, 1) == ss
    bad = RunConfig(name="x", dataset="d", models=[], conditions=["native"], levels=[8],
                    level_overrides={8: {"conditions": ["tel8k"]}})
    with pytest.raises(ValueError):
        bad.level_conditions(8)


class FakePipecatMessages:
    """The vendored judge's conversation: turn 1 calls calculate_wer, turn 2 is a closing text.
    Blocks are real SDK types, as the API returns them."""

    def __init__(self):
        self.calls = []

    async def create(self, **kw):
        from anthropic.types import TextBlock, ToolUseBlock
        self.calls.append(kw)
        json.dumps(kw["messages"])                    # what a batch request must be: plain JSON
        usage = SimpleNamespace(input_tokens=100, output_tokens=50, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        if kw["max_tokens"] == 0 or kw["messages"][-1]["role"] == "user" and \
                isinstance(kw["messages"][-1]["content"], list):
            content, stop = [TextBlock(type="text", text="done")], "end_turn"
        else:
            content = [ToolUseBlock(type="tool_use", id="toolu_1", name="calculate_wer",
                                    input={"errors": [], "normalized_reference": "a b",
                                           "normalized_hypothesis": "a b"})]
            stop = "tool_use"
        return SimpleNamespace(content=content, stop_reason=stop, stop_details=None, usage=usage)


def test_pipecat_judge_runs_its_turns_through_batches(monkeypatch):
    from asr_bench.judge.batch import enable_batch
    from asr_bench.judge.semantic_wer import SemanticWEREvaluator
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    realtime = SimpleNamespace(messages=FakePipecatMessages())
    ev = SemanticWEREvaluator(client=realtime)
    inner = FakePipecatMessages()
    batch = SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(inner)))

    async def go():
        await ev.preflight()
        enable_batch(ev, BatchingClient(batch, progress=lambda *_: None, **FAST))
        return await ev.aevaluate("Anna sells chairs.", "anna sells chairs")
    res = asyncio.run(go())
    assert res["errors"] == 0
    assert [c["max_tokens"] for c in realtime.messages.calls] == [0]        # only the warm-up
    assert len(batch.messages.batches.sent) == 2                            # tool turn, then closing turn
    assert ev.price_factor == BATCH_PRICE_FACTOR and ev.batch


def test_sample_frac_skips_judge_levels(monkeypatch):
    """--judge-sample-frac picks from other levels only; judge levels keep exactly --judge-sentences."""
    from asr_bench import scoring
    monkeypatch.setattr(scoring, "_lang_of", lambda r: r["sample_id"].split("_")[0])
    _judge_pick = scoring._judge_pick
    rows = [{"status": "ok", "level": lv, "sample_id": f"{lang}_{i}", "config_id": f"m-{lang}"}
            for lv in (1, 8) for lang in ("de", "fr") for i in range(200)]
    out = _judge_pick(rows, "r1", judge_levels={1}, frac=0.1, full_n=50)
    lv1 = [r for r in out if r["level"] == 1]
    lv8 = [r for r in out if r["level"] == 8]
    assert len(lv1) == 100                       # 50 per language, no extra 10%
    assert 0 < len(lv8) < 100                    # about 10% of 400
