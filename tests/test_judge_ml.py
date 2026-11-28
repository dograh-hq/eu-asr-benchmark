"""Multilingual judge, judge gate and the scoring refusal rule. No network, no keys:
the LLM is a fake client that answers from the request text."""
from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from asr_bench.judge import gate, gate_data
from asr_bench.judge import multilingual as ML
from asr_bench.judge.semantic_wer import JudgeUnavailable
from asr_bench.metrics.normalize_ml import SUPPORTED as ML1_LANGS
from asr_bench.metrics.wer import utterance_wer


# ---------------------------------------------------------------- fakes

class FakeMessages:
    """Stands in for anthropic.AsyncAnthropic().messages. `answer(user_text) -> reply text`."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    async def create(self, **kw):
        self.calls.append(kw)
        if kw["max_tokens"] == 0:
            text = ""
        else:
            text = self.answer(kw["messages"][-1]["content"], kw)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=40, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], usage=usage,
                               stop_reason="end_turn")


class FakeClient:
    def __init__(self, answer=lambda u, kw: '{"errors": []}'):
        self.messages = FakeMessages(answer)


def _pair(user_text):
    ref = re.search(r"<reference>(.*)</reference>", user_text, re.S).group(1)
    hyp = re.search(r"<hypothesis>(.*)</hypothesis>", user_text, re.S).group(1)
    return ref, hyp


def oracle(labels: dict):
    """Answers correctly for gate pairs: 0 errors when equivalent, one substitution otherwise."""
    def answer(user_text, kw):
        lab = labels[_pair(user_text)]
        if lab == "equivalent":
            return '{"errors": []}'
        return json.dumps({"errors": [{"type": "substitution", "reference": "x", "hypothesis": "y",
                                       "reason": "changed"}]})
    return answer


def judge_with(answer=None, **cfg_over):
    cfg = {**ML.load_ml_config(), **cfg_over}
    return ML.MultilingualJudge(client=FakeClient(answer or (lambda u, kw: '{"errors": []}')), cfg=cfg)


# ---------------------------------------------------------------- generator

@pytest.mark.parametrize("lang", ["de", "fr", "pl", "fi", "hu", "el", "en"])
def test_generator_labels(lang):
    rows = gate_data.build(lang)
    by = {}
    for r in rows:
        by.setdefault(r["transform"], []).append(r)
        assert r["hypothesis"] != r["reference"]
        assert r["label"] == ("equivalent" if r["transform"] in gate_data.EQUIVALENCES else "different")
        assert r["expect"] == ("zero" if r["label"] == "equivalent" else "nonzero")
    assert len({r["id"] for r in rows}) == len(rows)
    for t in gate_data.PERTURBATIONS:
        assert len(by[t]) == 10
    assert ("compound_split" in by) == (lang in gate_data.COMPOUND_LANGS)
    for r in by["num_words"]:                      # every digit spelled out
        assert not re.search(r"\d", r["hypothesis"])
    for r in by["case_punct"]:
        assert r["hypothesis"] == r["hypothesis"].lower() and not r["hypothesis"].endswith(".")
    for r in by["number_change"]:                  # the value differs, nothing else
        nums = lambda s: re.findall(r"\d+(?:[.,]\d+)?", s)
        assert nums(r["hypothesis"]) != nums(r["reference"])
        assert re.sub(r"\d", "", r["hypothesis"]) == re.sub(r"\d", "", r["reference"])
    for r in by["name_swap"]:
        assert set(r["hypothesis"].split()) != set(r["reference"].split())
    for r in by["content_drop"]:
        assert len(r["hypothesis"].split()) == len(r["reference"].split()) - 1


def test_known_spellings():
    de = {r["transform"]: r["hypothesis"] for r in gate_data.build("de") if r["sentence"] == "s08"}
    assert "sechs Komma fünf Prozent" in de["num_words"]
    assert "6,5" in de["case_punct"]                  # a decimal comma survives punctuation removal
    assert "6,5 Prozent" in de["pct_word"]
    fr = {r["transform"]: r["hypothesis"] for r in gate_data.build("fr") if r["sentence"] == "s00"}
    assert "trente-cinq" in fr["num_words"] and "trente cinq" in fr["asr_style"]
    el = {r["transform"]: r["hypothesis"] for r in gate_data.build("el") if r["sentence"] == "s01"}
    assert "σαράντα επτά" in el["num_words"]
    nl = [r for r in gate_data.build("nl") if r["transform"] == "compound_split"]
    assert any("bureau stoelen" in r["hypothesis"] for r in nl)


@pytest.mark.parametrize("lang", sorted(set(ML1_LANGS) & set(gate_data.GATE_LANGS)))
def test_labels_agree_with_ml1_plain_wer(lang):
    """Independent check of the labels: Dograh's ml-1 plain WER (no LLM) sees the number,
    case and punctuation rewrites as identical, and every perturbation as an error."""
    for r in gate_data.build(lang):
        w = utterance_wer(r["reference"], r["hypothesis"], lang=lang)
        if r["transform"] in ("case_punct", "pct_word") or (
                r["transform"] in ("num_words", "asr_style") and lang != "hu"):
            assert w.sub + w.dele + w.ins == 0, (r["id"], w.ref_norm, w.hyp_norm)
        if r["label"] == "different":
            assert w.sub + w.dele + w.ins > 0, r["id"]


def test_data_files_match_generator():
    for lang in gate_data.GATE_LANGS:
        assert gate_data.load(lang) == gate_data.build(lang), f"regenerate {lang}: scripts/gen_judge_gate.py"


def test_gate_sha_ignores_line_endings(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    gate_data.write("de", a)
    b.mkdir()
    (b / "de.jsonl").write_bytes((a / "de.jsonl").read_bytes().replace(b"\n", b"\r\n"))
    assert gate_data.file_sha("de", a) == gate_data.file_sha("de", b) == gate_data.file_sha("de")


def test_every_configured_language_has_gate_data():
    for lang in ML.load_ml_config()["languages"]:
        assert gate_data.load(lang), lang


# ---------------------------------------------------------------- prompt and parsing

def test_parse_reply_strict():
    assert ML.parse_reply('{"errors": []}') == []
    assert ML.parse_reply('```json\n{"errors": []}\n```') == []
    e = ML.parse_reply('{"errors": [{"type": "deletion", "reference": "nie", "hypothesis": "", "reason": "neg"}]}')
    assert e[0]["type"] == "deletion"
    for bad in ["", "no", "[]", '{"errors": {}}', '{"errors": [], "extra": 1}',
                '{"errors": [{"type": "swap", "reference": "a", "hypothesis": "b", "reason": ""}]}',
                '{"errors": [{"type": "deletion", "reference": "a", "hypothesis": "", "reason": 3}]}',
                '{"errors": [{"type": "deletion", "reference": "", "hypothesis": "", "reason": "x"}]}']:
        with pytest.raises(ML.JudgeParseError):
            ML.parse_reply(bad)


def test_word_counting_and_weights():
    assert ML.count_words("Anna sagt, dass 6,5 % gestiegen sind.") == 6
    assert ML.count_words("l'entrepôt - 1.000") == 2
    assert ML.error_weight({"type": "deletion", "reference": "al mare", "hypothesis": ""}) == 2
    assert ML.error_weight({"type": "insertion", "reference": "", "hypothesis": "nicht"}) == 1
    assert ML.error_weight({"type": "substitution", "reference": "47",
                            "hypothesis": "cinquante-sept"}) == 1


def test_prompt_carries_language_and_settings():
    j = judge_with()
    res = asyncio.run(j.aevaluate("Anna sagt, dass 47 Bürostühle im Lager sind.",
                                  "anna sagt dass siebenundvierzig büro stühle im lager sind", "de"))
    assert res["errors"] == 0 and res["wer"] == 0.0 and res["ref_words"] == 8
    kw = j.backend.client.messages.calls[-1]
    assert "Language: German (de)" in kw["messages"][0]["content"]
    assert "<hypothesis>anna sagt dass siebenundvierzig" in kw["messages"][0]["content"]
    assert kw["system"][0]["text"] == ML.SYSTEM_PROMPT
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kw["output_config"]["format"]["schema"] == ML.OUTPUT_SCHEMA
    assert kw["thinking"] == {"type": "adaptive", "display": "summarized"}   # as Pipecat's judge
    assert kw["output_config"]["effort"] == "medium"
    assert "temperature" not in kw                    # claude-sonnet-5-5 rejects a non-default one
    assert ML.PROMPT_FINGERPRINT in j.judge_id and "temperature=default" in j.judge_id
    for word in ("decimal comma", "compound", "fillers", "Negation", "different number"):
        assert word.lower() in ML.SYSTEM_PROMPT.lower()


def test_temperature_zero_when_configured():
    j = judge_with(temperature=0, request_extra={})
    asyncio.run(j.aevaluate("Jan prodává 35 židlí.", "Jan prodává 45 židlí.", "cs"))
    assert j.backend.client.messages.calls[-1]["temperature"] == 0
    assert "temperature=0" in j.judge_id


def test_errors_are_weighted_and_costed():
    reply = json.dumps({"errors": [
        {"type": "substitution", "reference": "Marco", "hypothesis": "Luca", "reason": "name"},
        {"type": "deletion", "reference": "al mare", "hypothesis": "", "reason": "dropped"}]})
    j = judge_with(lambda u, kw: reply)
    res = asyncio.run(j.aevaluate("Marco ha venduto la casa al mare.", "Luca ha venduto la casa.", "it"))
    assert res["errors"] == 3 and res["ref_words"] == 7 and res["wer"] == pytest.approx(3 / 7)
    assert res["trace"]["errors"][1]["reference"] == "al mare"
    assert j.cost_usd() == pytest.approx((1000 * j.price["input"] + 40 * j.price["output"]) / 1e6)


def test_retry_on_parse_failure_then_success():
    replies = iter(["Sure! Here is the JSON:", '{"errors": [}', '{"errors": []}'])
    j = judge_with(lambda u, kw: next(replies))
    res = asyncio.run(j.aevaluate("Ana vende 35 caixas.", "ana vende trinta e cinco caixas", "pt"))
    assert res["errors"] == 0 and len(res["trace"]["attempts"]) == 3
    calls = j.backend.client.messages.calls
    assert [m["role"] for m in calls[-1]["messages"]] == ["user", "assistant", "user", "assistant", "user"]
    assert "not valid" in calls[-1]["messages"][-1]["content"]


def test_gives_up_after_retries():
    j = judge_with(lambda u, kw: "not json", parse_retries=1)
    with pytest.raises(RuntimeError, match="unparsable after 2 attempts"):
        asyncio.run(j.aevaluate("Ana vende 35 caixas.", "Ana vende 45 caixas.", "pt"))


def test_empty_hypothesis_needs_no_call():
    j = judge_with(lambda u, kw: pytest.fail("no request expected"))
    res = asyncio.run(j.aevaluate("Ana vende 35 caixas.", "  ", "pt"))
    assert res["errors"] == 4 and res["wer"] == 1.0


def test_preflight_and_missing_key(monkeypatch):
    j = judge_with()
    asyncio.run(j.preflight())
    assert j.backend.client.messages.calls[0]["max_tokens"] == 0
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(JudgeUnavailable, match="ANTHROPIC_API_KEY"):
        ML.MultilingualJudge()


# ---------------------------------------------------------------- gate

def _labels(lang):
    return {(r["reference"], r["hypothesis"]): r["label"] for r in gate_data.load(lang)}


def test_gate_passes_a_correct_judge_and_fails_a_lenient_one(tmp_path):
    good = judge_with(oracle(_labels("de")))
    r = asyncio.run(gate.run_gate(good, "de", rdir=tmp_path, progress=lambda *_: None))
    assert r["passed"] and r["equivalent"]["rate"] == 1.0 and r["different"]["rate"] == 1.0
    assert r["data_sha256"] == gate_data.file_sha("de") and r["judge_id"] == good.judge_id
    assert gate.gate_status("de", good.judge_id, rdir=tmp_path) == (True, "passed")

    lenient = judge_with()                            # says 0 errors to everything
    r = asyncio.run(gate.run_gate(lenient, "fr", rdir=tmp_path, progress=lambda *_: None))
    assert not r["passed"] and r["different"]["rate"] == 0.0 and len(r["disagreements"]) == 40
    ok, why = gate.gate_status("fr", lenient.judge_id, rdir=tmp_path)
    assert not ok and "FAILED" in why


def test_gate_threshold_edge(tmp_path):
    labels = _labels("es")
    eq = sorted(k for k, v in labels.items() if v == "equivalent")
    flagged = set(eq[:3])                              # 3 of 42 wrong -> 92.9% < 95%
    base = oracle(labels)

    def answer(u, kw):
        return '{"errors": [{"type": "substitution", "reference": "a", "hypothesis": "b", "reason": "x"}]}' \
            if _pair(u) in flagged else base(u, kw)
    r = asyncio.run(gate.run_gate(judge_with(answer), "es", rdir=tmp_path, progress=lambda *_: None))
    assert r["equivalent"]["agree"] == len(eq) - 3 and not r["passed"]
    flagged = set(eq[:2])                              # 2 wrong -> 95.2% passes
    r = asyncio.run(gate.run_gate(judge_with(answer), "es", rdir=tmp_path, progress=lambda *_: None))
    assert r["passed"]


def test_gate_status_invalidated_by_judge_or_data_change(tmp_path):
    j = judge_with(oracle(_labels("it")))
    asyncio.run(gate.run_gate(j, "it", rdir=tmp_path, progress=lambda *_: None))
    ok, why = gate.gate_status("it", j.judge_id.replace("rev=", "rev=x"), rdir=tmp_path)
    assert not ok and "different judge" in why
    d = tmp_path / "data"
    gate_data.write("it", d)
    (d / "it.jsonl").write_text((d / "it.jsonl").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    ok, why = gate.gate_status("it", j.judge_id, data_dir=d, rdir=tmp_path)
    assert not ok and "data changed" in why
    ok, why = gate.gate_status("pl", j.judge_id, rdir=tmp_path)
    assert not ok and "no judge-gate result" in why


def test_plan_gate_projection():
    per, _ = ML.estimate_ml_per_item_usd()
    p = gate.plan_gate(["de", "fr"], per)
    assert p["items"] == {"de": 90, "fr": 82} and p["projected_usd"] == pytest.approx(172 * per)


def test_judge_gate_cli_needs_yes(monkeypatch):
    from typer.testing import CliRunner
    from asr_bench.cli import app
    monkeypatch.setattr(ML.MultilingualJudge, "__init__",
                        lambda self, *a, **k: pytest.fail("must not build a judge without --yes"))
    res = CliRunner().invoke(app, ["judge-gate", "--lang", "de,fr"])
    assert res.exit_code == 2
    assert "de: 90 pairs on claude-haiku-5-5" in res.output and "then claude-sonnet-5-5" in res.output
    assert "projected" in res.output and "--yes" in res.output


# ---------------------------------------------------------------- model ladder (Haiku first)

HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"


def _ladder_judges(monkeypatch, haiku_fails=()):
    """MultilingualJudge whose fake answers depend on its model: Sonnet always answers the gate
    correctly, Haiku answers correctly except for languages in haiku_fails (says 0 errors)."""
    labels = {}
    for l in ("de", "fr"):
        labels.update({k: (v, l) for k, v in _labels(l).items()})
    real = ML.MultilingualJudge

    class LadderJudge(real):
        def __init__(self, client=None, cfg=None):
            m = (cfg or ML.load_ml_config())["model"]

            def answer(u, kw):
                lab, lang = labels[_pair(u)]
                if m == HAIKU and lang in haiku_fails:
                    return '{"errors": []}'
                return oracle({_pair(u): lab})(u, kw)
            super().__init__(client=FakeClient(answer), cfg=cfg)
    monkeypatch.setattr(ML, "MultilingualJudge", LadderJudge)
    return real


def test_judge_gate_escalates_only_failed_languages(monkeypatch, gate_dir):
    from typer.testing import CliRunner
    from asr_bench.cli import app
    _ladder_judges(monkeypatch, haiku_fails={"fr"})
    res = CliRunner().invoke(app, ["judge-gate", "--lang", "de,fr", "--no-batch", "--yes"])
    assert res.exit_code == 0, res.output
    assert sorted(f.name for f in gate_dir.iterdir()) == [
        f"de.{HAIKU}.json", f"fr.{HAIKU}.json", f"fr.{SONNET}.json"]     # de never ran on Sonnet
    assert json.loads((gate_dir / f"fr.{HAIKU}.json").read_text())["passed"] is False
    assert f"scoring will use: de {HAIKU}, fr {SONNET}" in res.output


def test_judge_gate_no_escalate_stops_after_haiku(monkeypatch, gate_dir):
    from typer.testing import CliRunner
    from asr_bench.cli import app
    _ladder_judges(monkeypatch, haiku_fails={"fr"})
    res = CliRunner().invoke(app, ["judge-gate", "--lang", "de,fr", "--no-batch", "--no-escalate", "--yes"])
    assert res.exit_code == 1
    assert not (gate_dir / f"fr.{SONNET}.json").exists()
    assert "failed on every model tried: fr" in res.output


def test_scoring_uses_each_languages_gated_model(tmp_path, gate_dir):
    from asr_bench.scoring import score_run
    from asr_bench.storage import connect
    db = tmp_path / "b.sqlite"
    _make_run(db, [DE, FR])
    cfg = ML.load_ml_config()
    jid = {m: ML.judge_identity(ML.for_model(cfg, m)) for m in (HAIKU, SONNET)}
    _pass("de", jid[HAIKU], gate_dir, model=HAIKU)
    _pass("fr", jid[HAIKU], gate_dir, model=HAIKU, passed=False)     # Haiku failed fr ...
    _pass("fr", jid[SONNET], gate_dir, model=SONNET)                 # ... Sonnet passed it
    client = FakeClient()
    sid = score_run(db, "r1", judge=True, ml_judge_client=client, progress=lambda *_: None)
    conn = connect(db)
    got = dict(conn.execute("SELECT sample_id, judge FROM semantic_wer WHERE score_id=?", (sid,)).fetchall())
    conn.close()
    assert got == {"s0": jid[HAIKU], "s1": jid[SONNET]}
    models = sorted(c["model"] for c in client.messages.calls if c["max_tokens"])
    assert models == [HAIKU, SONNET]
    assert json.loads((db.parent / "judge-cost.json").read_text())["model"] ==         f"ml:anthropic:{HAIKU}+ml:anthropic:{SONNET}"


def test_english_uses_haiku_only_after_its_gate_passes(tmp_path, gate_dir, monkeypatch):
    from asr_bench.judge import semantic_wer as J
    from asr_bench.scoring import english_model, score_run
    from asr_bench.storage import connect

    async def ok(self):
        return None

    async def fake_eval(self, reference, hypothesis):
        return {"ref_words": 4, "errors": 0, "wer": 0.0, "trace": {}}
    monkeypatch.setattr(J.SemanticWEREvaluator, "preflight", ok)
    monkeypatch.setattr(J.SemanticWEREvaluator, "aevaluate", fake_eval)
    assert english_model()[0] == SONNET                     # no English gate yet: Pipecat's model
    _pass("en", J.english_judge_identity(HAIKU), gate_dir, model=HAIKU, passed=False)
    assert english_model()[0] == SONNET                     # Haiku failed: still Sonnet
    _pass("en", J.english_judge_identity(HAIKU), gate_dir, model=HAIKU)
    assert english_model() == (HAIKU, "passed the English judge gate")
    db = tmp_path / "b.sqlite"
    _make_run(db, [("en", "Anna sells 35 chairs.", "anna sells thirty five chairs")])
    sid = score_run(db, "r1", judge=True, judge_client=SimpleNamespace(), progress=lambda *_: None)
    conn = connect(db)
    (judge,) = conn.execute("SELECT judge FROM semantic_wer WHERE score_id=?", (sid,)).fetchone()
    conn.close()
    assert judge == J.english_judge_identity(HAIKU)


# ---------------------------------------------------------------- scoring

def _make_run(db, langs_texts):
    from asr_bench.datasets.manifest import Sample
    from asr_bench.storage import connect
    conn = connect(db)
    conn.execute("INSERT INTO runs (run_id, dataset_hash, status) VALUES ('r1', 'h1', 'done')")
    for i, (lang, ref, hyp) in enumerate(langs_texts):
        s = Sample(id=f"s{i}", audio={}, sample_rate={}, original_sample_rate=16000, duration_s=1.0,
                   pad_s=0.0, reference=ref, languages=[lang])
        conn.execute("INSERT INTO samples VALUES ('h1', ?, ?)", (s.id, s.model_dump_json()))
        conn.execute("INSERT INTO results (run_id, config_id, sample_id, condition, level, repeat, attempt,"
                     " phase, status, text) VALUES ('r1', 'c1', ?, 'native', 1.0, 0, 0, 'measured', 'ok', ?)",
                     (s.id, hyp))
    conn.commit()
    conn.close()


@pytest.fixture
def gate_dir(tmp_path, monkeypatch):
    d = tmp_path / "gate-results"
    monkeypatch.setattr(gate, "results_dir", lambda cfg=None: d)
    return d


def _pass(lang, judge_id, d, model=None, passed=True):
    """Store a gate result for one ladder model (default: the first, which judge_with() uses)."""
    model = model or ML.load_ml_config()["model"]
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{lang}.{model}.json").write_text(json.dumps(
        {"lang": lang, "passed": passed, "judge_id": judge_id, "model": model,
         "data_sha256": gate_data.file_sha(lang),
         "equivalent": {"rate": 1.0 if passed else 0.5}, "different": {"rate": 1.0}}), encoding="utf-8")


DE = ("de", "Anna sagt, dass 47 Bürostühle im Lager sind.", "anna sagt dass siebenundvierzig bürostühle im lager sind")
FR = ("fr", "Claire vend 35 chaises au marché.", "claire vend trente-cinq chaises au marché")


def test_scoring_refuses_unvalidated_language(tmp_path, gate_dir):
    from asr_bench.scoring import score_run
    from asr_bench.storage import connect
    db = tmp_path / "b.sqlite"
    _make_run(db, [DE, FR])
    jid = judge_with().judge_id
    _pass("de", jid, gate_dir)                         # fr has no gate pass
    with pytest.raises(JudgeUnavailable, match=r"fr: .*no judge-gate result") as e:
        score_run(db, "r1", judge=True, ml_judge_client=FakeClient(), progress=lambda *_: None)
    assert "de:" not in str(e.value)
    conn = connect(db)
    assert conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 0     # nothing written
    conn.close()
    # plain WER is still free and allowed
    score_run(db, "r1", judge=False, progress=lambda *_: None)


def test_scoring_refuses_unconfigured_language(tmp_path, gate_dir, monkeypatch):
    from asr_bench.scoring import score_run
    db = tmp_path / "b.sqlite"
    _make_run(db, [DE])
    cfg = {**ML.load_ml_config(), "languages": ["fr"]}
    monkeypatch.setattr(ML, "load_ml_config", lambda: cfg)
    _pass("de", judge_with().judge_id, gate_dir)
    with pytest.raises(JudgeUnavailable, match="de: not in multilingual.languages"):
        score_run(db, "r1", judge=True, ml_judge_client=FakeClient(), progress=lambda *_: None)


def test_scoring_judges_validated_languages(tmp_path, gate_dir):
    from asr_bench.scoring import score_run
    from asr_bench.storage import connect
    db = tmp_path / "b.sqlite"
    _make_run(db, [DE, FR])
    jid = judge_with().judge_id
    _pass("de", jid, gate_dir)
    _pass("fr", jid, gate_dir)
    client = FakeClient()
    sid = score_run(db, "r1", judge=True, ml_judge_client=client, progress=lambda *_: None)
    conn = connect(db)
    rows = conn.execute("SELECT sample_id, judge, ref_words, errors FROM semantic_wer WHERE score_id=?",
                        (sid,)).fetchall()
    conn.close()
    assert sorted((r[0], r[1], r[2], r[3]) for r in rows) == [("s0", jid, 8, 0), ("s1", jid, 6, 0)]
    langs = {c["messages"][0]["content"].split("\n")[0] for c in client.messages.calls if c["max_tokens"]}
    assert langs == {"Language: German (de)", "Language: French (fr)"}
    assert json.loads((db.parent / "judge-cost.json").read_text())["model"] == "ml:anthropic:claude-haiku-5-5"


def test_mixed_run_routes_english_to_vendored_judge(tmp_path, gate_dir, monkeypatch):
    from asr_bench.judge import semantic_wer as J
    from asr_bench.scoring import score_run
    from asr_bench.storage import connect

    async def ok(self):
        return None

    async def fake_eval(self, reference, hypothesis):
        return {"ref_words": 5, "errors": 1, "wer": 0.2, "trace": {"vendored": True}}
    monkeypatch.setattr(J.SemanticWEREvaluator, "preflight", ok)
    monkeypatch.setattr(J.SemanticWEREvaluator, "aevaluate", fake_eval)
    db = tmp_path / "b.sqlite"
    _make_run(db, [DE, ("en", "Anna sells 35 chairs.", "anna sells thirty five chairs")])
    jid = judge_with().judge_id
    _pass("de", jid, gate_dir)
    sid = score_run(db, "r1", judge=True, judge_client=SimpleNamespace(), ml_judge_client=FakeClient(),
                    progress=lambda *_: None)
    conn = connect(db)
    got = dict(conn.execute("SELECT sample_id, judge FROM semantic_wer WHERE score_id=?", (sid,)).fetchall())
    conn.close()
    assert got["s0"] == jid and got["s1"].startswith("claude-sonnet-5-5 ") and "ml " not in got["s1"]


def test_english_only_path_unchanged(tmp_path, gate_dir, monkeypatch):
    """No multilingual config is read and no gate is consulted for an English-only run."""
    from asr_bench.judge import semantic_wer as J
    from asr_bench.scoring import plan_judge, score_run
    from asr_bench.storage import connect

    async def ok(self):
        return None

    async def fake_eval(self, reference, hypothesis):
        return {"ref_words": 4, "errors": 0, "wer": 0.0, "trace": {}}
    monkeypatch.setattr(J.SemanticWEREvaluator, "preflight", ok)
    monkeypatch.setattr(J.SemanticWEREvaluator, "aevaluate", fake_eval)
    monkeypatch.setattr(ML, "load_ml_config", lambda: pytest.fail("multilingual config read"))
    db = tmp_path / "b.sqlite"
    _make_run(db, [("en", "Anna sells 35 chairs.", "anna sells thirty five chairs")])
    p = plan_judge(db, "r1")
    assert set(p) == {"model", "items", "per_item_usd", "projected_usd", "source", "exact_skipped", "batch",
                      "english"}
    assert p["english"].startswith("claude-sonnet-5-5 (no English gate pass")
    assert p["exact_skipped"] == 0 and p["batch"] is False
    assert p["model"] == "claude-sonnet-5-5" and p["items"] == 1
    sid = score_run(db, "r1", judge=True, judge_client=SimpleNamespace(), progress=lambda *_: None)
    conn = connect(db)
    (judge,) = conn.execute("SELECT judge FROM semantic_wer WHERE score_id=?", (sid,)).fetchone()
    conn.close()
    assert judge.startswith("claude-sonnet-5-5 effort=medium")


def test_plan_judge_prices_languages_separately(tmp_path, gate_dir):
    from asr_bench.judge.semantic_wer import estimate_per_item_usd
    from asr_bench.scoring import plan_judge
    db = tmp_path / "b.sqlite"
    _make_run(db, [DE, FR, ("en", "Anna sells 35 chairs.", "anna sells 35 chairs")])
    # no gate pass yet: every language is priced at the last, dearest ladder model (Sonnet)
    p = plan_judge(db, "r1")
    sonnet, _ = ML.estimate_ml_per_item_usd(model="claude-sonnet-5-5")
    haiku, _ = ML.estimate_ml_per_item_usd(model="claude-haiku-5-5")
    en_sonnet, _ = estimate_per_item_usd("claude-sonnet-5-5")
    assert p["items"] == 3 and p["projected_usd"] == pytest.approx(2 * sonnet + en_sonnet)
    assert "2 non-English on claude-sonnet-5-5" in p["source"] and "1 English" in p["source"]
    # de passes on Haiku: priced at Haiku; fr stays on Sonnet
    _pass("de", judge_with().judge_id, gate_dir)
    p = plan_judge(db, "r1")
    assert p["projected_usd"] == pytest.approx(haiku + sonnet + en_sonnet)
    assert p["languages"] == {"de": "claude-haiku-5-5", "fr": "claude-sonnet-5-5 (no gate pass yet)"}
    assert haiku < sonnet / 10


def test_mixed_run_cost_record_feeds_both_projections(tmp_path):
    """A mixed run records the router's combined model; both judges' projections must use it
    (before the fix they fell back to the configs/judge.yaml estimate, ~4x too high)."""
    from asr_bench.judge.semantic_wer import estimate_per_item_usd, measured_for
    path = tmp_path / "judge-cost.json"
    combined = {"model": "claude-sonnet-5-5+ml:anthropic:claude-sonnet-5-5", "score_id": "s1",
                "items": 278, "usd": 0.4768, "price_factor": 0.5}
    path.write_text(json.dumps(combined))
    en, en_src = estimate_per_item_usd("claude-sonnet-5-5", path, 0.5)
    ml, ml_src = ML.estimate_ml_per_item_usd(path, 0.5, model="claude-sonnet-5-5")
    assert abs(en - 0.4768 / 278) < 1e-9 and abs(ml - 0.4768 / 278) < 1e-9
    assert "blended" in en_src and "blended" in ml_src
    # newer records carry per-judge parts: each judge gets its own cost
    parts = {**combined, "parts": {"claude-sonnet-5-5": {"items": 52, "usd": 0.2},
                                   "ml:anthropic:claude-sonnet-5-5": {"items": 226, "usd": 0.2768}}}
    assert measured_for(parts, "claude-sonnet-5-5")[:2] == (0.4, 52)
    assert measured_for(parts, "ml:anthropic:claude-sonnet-5-5")[1] == 226
    assert measured_for(parts, "claude-haiku-5-5") is None
    assert measured_for({"model": "x", "items": 0, "usd": 1}, "x") is None


def test_router_counts_items_per_judge():
    class J:
        def __init__(self, model):
            self.model, self.judge_id = model, model

        def usage(self):
            return {"output_tokens": 10}

        def cost_usd(self):
            return 0.01

        async def aevaluate(self, ref, hyp, lang):
            return {"ref_words": 1, "errors": 0, "wer": 0.0, "trace": {}}
    r = ML.JudgeRouter(ml=J("ml:a:m"), by_lang={"de": J("ml:a:n")})
    for lang in ("fr", "fr", "de"):
        asyncio.run(r.aevaluate("a", "a", lang))
    p = r.parts()
    assert p["ml:a:m"]["items"] == 2 and p["ml:a:n"]["items"] == 1
