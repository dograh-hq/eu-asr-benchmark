"""Per-file repo/fields overrides in the HF parquet importer (used for Norwegian FLEURS)."""
import io
import wave

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from asr_bench.datasets.importer import iter_hf_parquet


def _wav(n=1600, rate=16000) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(b"\x00\x00" * n)
    return b.getvalue()


def test_override_schema_and_duration(tmp_path):
    cfg = {
        "hf": {"repo": "base/repo", "revision": "r1", "files": [{
            "path": "nb_no/test/0000.parquet", "repo": "google/fleurs", "revision": "abc",
            "lang": "no", "prefix": "fleurs-no-",
            "fields": {"id": "path", "reference": "raw_transcription", "duration": "num_samples"},
            "duration_from_samples": 16000}]},
        "fields": {"id": "file_name", "audio": "audio", "reference": "text", "duration": "duration"},
        "sample": {"n": 2, "seed": 7, "max_duration_s": 20, "unique_text": True},
    }
    rows = [{"path": f"/x/{i}.wav", "audio": {"bytes": _wav(), "path": None},
             "raw_transcription": t, "num_samples": s}
            for i, (t, s) in enumerate([("Hei der.", 32000), ("Hei der.", 48000),
                                        ("God dag.", 16000), ("Lang.", 16000 * 30)])]
    cache = tmp_path / "_cache"
    cache.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), cache / "google__fleurs__nb_no__test__0000.parquet")
    got = list(iter_hf_parquet(cfg, cache))           # cached file present: no download
    assert {r.lang for r in got} == {"no"}
    assert all(r.id.startswith("fleurs-no-") for r in got)
    refs = sorted(r.reference for r in got)
    assert refs == ["God dag.", "Hei der."]           # duplicate sentence and >20 s clip dropped
    assert {r.metadata["source_duration_s"] for r in got} <= {1.0, 2.0}


def test_eu_fleurs16_config_covers_16_languages():
    cfg = yaml.safe_load(open("configs/datasets/eu-fleurs16.yaml", encoding="utf-8"))
    langs = [f["lang"] for f in cfg["hf"]["files"]]
    assert sorted(langs) == sorted("de fr es it pt nl pl en cs da sv no fi ro hu el".split())
    assert len(set(langs)) == 16


def test_eu_fleurs8_config_covers_the_8_chosen_languages():
    cfg = yaml.safe_load(open("configs/datasets/eu-fleurs8.yaml", encoding="utf-8"))
    langs = [f["lang"] for f in cfg["hf"]["files"]]
    assert sorted(langs) == sorted("de fr en it es nl pl sv".split())
    assert all(f["path"].startswith("data/fleurs/") for f in cfg["hf"]["files"])
