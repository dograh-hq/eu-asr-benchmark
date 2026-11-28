"""European-language support: normalizers, language resolution, codecs, end to end on the mock."""
import json
import shutil
import sqlite3
import warnings

import numpy as np
import pytest

from asr_bench import runner
from asr_bench.datasets import conditions as C
from asr_bench.datasets.importer import RawRow, import_dataset, stratified_pick
from asr_bench.datasets.manifest import dataset_hash, read_manifest
from asr_bench.metrics.normalize_ml import normalize_ml
from asr_bench.metrics.olb.multilingual import olb_counts
from asr_bench.metrics.wer import utterance_wer, variant_counts
from asr_bench.scoring import normalizer_key


# ---------- ml-1 normalizer: the OLB failure cases must score 0 errors ----------

@pytest.mark.parametrize("lang,ref,hyp", [
    ("fr", "Il a vingt-trois ans.", "il a 23 ans"),
    ("fr", "trois virgule vingt-cinq", "3,25"),
    ("fr", "L'homme est là.", "l homme est là"),
    ("de", "Es sind 3,5 % mehr.", "es sind drei komma fünf prozent mehr"),
    ("de", "Das war 1987.", "das war neunzehnhundertsiebenundachtzig"),
    ("de", "Es kamen 10.000 Leute", "es kamen zehntausend leute"),
    ("de", "Der Kunden Service ruft an", "der Kundenservice ruft an"),
    ("de", "Meine Nummer ist 0176 1234567", "meine nummer ist null eins sieben sechs eins zwei drei vier fünf sechs sieben"),
    ("de", "Ich fahre einen B.M.W.", "ich fahre einen bmw"),
    ("de", "Äh, ich weiß nicht", "ich weiß nicht"),
    ("es", "Son 25 €", "son veinticinco euros"),
    ("it", "Sono le 3 e 10", "sono le tre e dieci"),
    ("nl", "In 1995 was het 2,5 graden", "in negentienhonderdvijfennegentig was het twee komma vijf graden"),
    ("pl", "Mam 21 lat", "mam dwadzieścia jeden lat"),
    ("pt", "São 12 % de 300", "são doze por cento de trezentos"),
])
def test_ml_normalizer_equivalences(lang, ref, hyp):
    w = utterance_wer(ref, hyp, lang=lang)
    assert w.errors == 0, (w.ref_norm, w.hyp_norm)


def test_ml_keeps_real_differences():
    assert utterance_wer("un café", "un cafe", lang="fr").errors == 1      # diacritics kept
    assert utterance_wer("w domu", "domu", lang="pl").errors == 1          # 'w' is a word, not a letter run
    assert normalize_ml("y a", "es") == "y a"                               # Spanish 'y' stays a word
    assert utterance_wer("drei", "vier", lang="de").errors == 1


def test_olb_reproduces_upstream_counting():
    assert olb_counts("Il a vingt-trois ans", "il a 23 ans", "fr")["total"] == 2   # known OLB fault
    assert olb_counts("der Kunden Service", "der Kundenservice", "de")["total"] == 0
    v = variant_counts("Il a vingt-trois ans", "il a 23 ans", "fr")
    olb = [k for k in v if k.startswith("olb-")][0]
    assert v[olb][1:] != (0, 0, 0) and v["cer"][1:] == (0, 0, 0)


def test_english_path_and_ids_unchanged():
    assert normalizer_key({"en"}) == "en-1"
    assert normalizer_key({"de", "fr"}).startswith("ml-1+olb-1")
    assert utterance_wer("I have 5 apples.", "i have five apples").errors == 0


# ---------- G.711 and AMR ----------

def test_g711_bit_exact_with_reference():
    audioop = pytest.importorskip("audioop")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = np.arange(-32768, 32768, dtype=np.int16)
        b = x.astype("<i2").tobytes()
        assert (C.lin2alaw(x) == np.frombuffer(audioop.lin2alaw(b, 2), np.uint8)).all()
        assert (C.lin2ulaw(x) == np.frombuffer(audioop.lin2ulaw(b, 2), np.uint8)).all()
        codes = np.arange(256, dtype=np.uint8)
        assert (C.alaw2lin(codes) == np.frombuffer(audioop.alaw2lin(codes.tobytes(), 2), "<i2")).all()
        assert (C.ulaw2lin(codes) == np.frombuffer(audioop.ulaw2lin(codes.tobytes(), 2), "<i2")).all()


def test_twilio_eu_condition_is_8k_and_deterministic():
    sr = 16000
    t = np.arange(sr) / sr
    x = (0.3 * np.sin(2 * np.pi * 1000 * t) + 0.2 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)
    y, ysr = C.apply("twilio-eu", x, sr)
    y2, _ = C.apply("twilio-eu", x, sr)
    assert ysr == 8000 and len(y) == 8000 and np.array_equal(y, y2)
    spec = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / ysr)
    tone = spec[np.argmin(abs(f - 1000))]
    assert tone > 100 * np.median(spec)                 # 1 kHz survives two companding passes
    assert f.max() <= 4000                              # 6 kHz is above the 8 kHz Nyquist: gone


def _ffmpeg_amr():
    try:
        import subprocess
        p = C.ffmpeg_path()
        enc = subprocess.run([p, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        return "libopencore_amrnb" in enc and "libvo_amrwbenc" in enc
    except Exception:
        return False


@pytest.mark.skipif(not _ffmpeg_amr(), reason="ffmpeg with AMR encoders not installed (box only)")
def test_amr_conditions_roundtrip():
    sr = 16000
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
    for name, rate in (("mobile-twilio", 8000), ("wideband", 16000)):
        y, ysr = C.apply(name, x, sr)
        assert ysr == rate and len(y) == rate
        assert np.array_equal(y, C.apply(name, x, sr)[0])


# ---------- sampling, language resolution ----------

def test_stratified_pick_covers_durations_and_is_reproducible():
    d = [float(i) for i in range(1000)]
    p = stratified_pick(d, 10, 7)
    assert p == stratified_pick(d, 10, 7) and len(p) == 10
    assert sorted(p)[0] < 100 and sorted(p)[-1] >= 900          # one pick per decile
    assert stratified_pick(d[:5], 10, 7) == set(range(5))


def test_resolve_for_lang():
    m = {"key": "x", "mode": "streaming", "params": {"model": "nova-3"},
         "languages": {"de": "de", "fr": "fr"}}
    de, fr = runner.resolve_for_lang(m, "de"), runner.resolve_for_lang(m, "fr")
    assert de["params"] == {"model": "nova-3", "language": "de"} and de["lang"] == "de"
    assert "languages" not in de and runner.resolve_for_lang(m, "pl") is None
    from asr_bench.storage import config_id
    assert config_id(de) != config_id(fr)
    # adding a language to the map must not change existing languages' ids
    m2 = {**m, "languages": {**m["languages"], "pl": "pl"}}
    assert config_id(runner.resolve_for_lang(m2, "de")) == config_id(de)
    multi = {**m, "languages": {"*": "multi"}, "language_param": "lang"}
    assert runner.resolve_for_lang(multi, "pl")["params"]["lang"] == "multi"
    legacy = {"key": "en", "params": {"language": "en"}}
    assert runner.resolve_for_lang(legacy, "de") is legacy


def test_mini_dataset_hash_unchanged(mini_dataset):
    info = json.loads((mini_dataset / "dataset.json").read_text())
    samples = read_manifest(mini_dataset / "manifest.jsonl")
    assert all(s.lang == "en" for s in samples)
    assert dataset_hash(mini_dataset, samples, info["params"]) == info["hash"]


# ---------- end to end on the mock: de + fr, twilio-eu, one model lacks fr ----------

GERMAN = ["Der Kundenservice ruft um 3 Uhr an.", "Es sind 3,5 % mehr als 1987.",
          "Meine Nummer ist 0176 1234567.", "Wir haben 10.000 Euro bezahlt."]
FRENCH = ["Il a vingt-trois ans.", "L'homme est arrivé à 9 heures.",
          "Le prix est de 3,25 euros.", "Nous sommes 12 personnes."]


@pytest.fixture(scope="module")
def ml_dataset(mini_dataset, tmp_path_factory):
    srcs = read_manifest(mini_dataset / "manifest.jsonl")

    def rows():
        for lang, texts in (("de", GERMAN), ("fr", FRENCH)):
            for s, text in zip(srcs, texts):
                audio = (mini_dataset / s.audio["native"]).read_bytes()
                yield RawRow(f"{lang}-{s.id[:8]}", audio, text, {}, lang=lang)
    out = tmp_path_factory.mktemp("ml") / "ml-mini"
    info = import_dataset({"name": "ml-mini", "conditions": ["native", "twilio-eu"],
                           "reference_origin": "test"}, out, rows=rows())
    assert info["languages"] == {"de": 4, "fr": 4}
    assert info["params"]["conditions"] == {"native": "orig (capped at 16k)", "twilio-eu": C.VERSIONS["twilio-eu"]}
    return out


def test_default_conditions_params_unchanged(mini_dataset, tmp_path):
    s = read_manifest(mini_dataset / "manifest.jsonl")[0]
    one = iter([RawRow(s.id, (mini_dataset / s.audio["native"]).read_bytes(), s.reference, {})])
    info = import_dataset({"name": "x"}, tmp_path / "x", rows=one)
    assert info["params"]["conditions"] == {"native": "orig (capped at 16k)", "tel8k": 8000}
    assert read_manifest(tmp_path / "x" / "manifest.jsonl")[0].languages == ["en"]


def test_multilingual_run_end_to_end(ml_dataset, tmp_path, monkeypatch):
    from asr_bench.adapters.mock_server import MockBehaviour, MockServer
    from asr_bench.judge.semantic_wer import JudgeUnavailable
    from asr_bench.pipeline import loop
    from asr_bench.report.aggregate import aggregate
    from asr_bench.report.html import write_report
    from asr_bench.scoring import score_run

    real = runner.load_model_config

    def fake(key, subst=None):
        if key == "mock-stream-de-only":
            m = real("mock-stream", subst)
            m.update(key=key, languages={"de": "de"}, region="eu")
            return m
        return real(key, subst)
    monkeypatch.setattr(runner, "load_model_config", fake)

    db = tmp_path / "bench.sqlite"
    rc = runner.RunConfig(name="ml", dataset=str(ml_dataset), models=["mock-batch", "mock-stream-de-only"],
                          conditions=["twilio-eu"], levels=[1], drain_quiet_s=0.4, warmup=False,
                          db=str(db), mock={"delay_s": 0.05})
    texts = runner.texts_for(rc)
    srv = MockServer(MockBehaviour(**rc.mock), texts).start()
    try:
        p = runner.plan(rc, {"MOCK_WS": srv.ws_url, "MOCK_HTTP": srv.http_url})
        assert p.languages == ["de", "fr"]
        assert p.unsupported == [{"model": "mock-stream-de-only", "lang": "fr", "samples": 4}]
        assert sorted((u.model["key"], u.model.get("lang")) for u in p.units) == \
            [("mock-batch", None), ("mock-stream-de-only", "de")]
        run_id = loop.run(runner.execute(p, progress=lambda *_: None))
    finally:
        srv.stop()

    with pytest.raises(JudgeUnavailable, match="not validated for"):   # no judge-gate pass for de/fr
        score_run(db, run_id, judge=True, judge_client=object())
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 0

    sid = score_run(db, run_id)
    agg = aggregate(db, run_id, sid, resamples=50)
    rows = {(r["model"], r["lang"]): r for r in agg["rows"]}
    assert set(rows) == {("mock-batch", "de+fr"), ("mock-stream-de-only", "de")}
    de = rows[("mock-stream-de-only", "de")]
    assert de["completion"] == 1.0 and de["pooled_wer"] == 0.0     # mock echoes the reference
    assert de["olb_wer"] is not None and de["cer"] == 0.0 and de["region"] == "eu"
    assert agg["run"]["validity"]["unsupported"][0]["lang"] == "fr"
    page = write_report(db, run_id, sid, tmp_path / "rep").read_text(encoding="utf-8")
    assert "Language × model" in page and "N/A" in page and "OLB WER" in page
    conn = sqlite3.connect(db)
    cfg = json.loads(conn.execute("SELECT config FROM model_configs WHERE key='mock-stream-de-only'").fetchone()[0])
    assert cfg["lang"] == "de" and cfg["params"]["language"] == "de"
