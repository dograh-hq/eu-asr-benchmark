"""Golden replay [D14]: stored raw timestamps -> aggregate must match exactly."""
import json
import shutil
from pathlib import Path

import pytest

from asr_bench.report.aggregate import aggregate
from asr_bench.report.html import write_report
from asr_bench.report.verify import verify

GOLD = Path(__file__).parent / "golden"


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    if not (GOLD / "golden.sqlite").exists():
        pytest.skip("golden fixture missing; run tests/golden/make_golden.py")
    d = tmp_path_factory.mktemp("g")
    shutil.copy(GOLD / "golden.sqlite", d / "golden.sqlite")
    exp = json.loads((GOLD / "expected.json").read_text())
    roles = json.loads((GOLD / "roles.json").read_text())
    return d / "golden.sqlite", exp, roles


def test_replay_matches_exactly(golden):
    db, exp, _ = golden
    got = json.loads(json.dumps(aggregate(db, "golden-run", exp["run"]["score_id"], resamples=200),
                                sort_keys=True))
    assert got == exp


def test_scripted_outcomes_are_reported(golden):
    _, exp, roles = golden
    for row in exp["rows"]:
        st = row["statuses"]
        assert row["attempted"] == 4
        assert st.get("ok") == 2                       # ok + two_seg
        assert sum(v for k, v in st.items() if k != "ok") == 2   # 429 + timeout
        assert row["completion"] == 0.5
        assert row["pooled_wer"] == 0.0                # mock echoes the reference


def test_report_then_verify_is_clean(golden, tmp_path):
    db, exp, _ = golden
    write_report(db, "golden-run", exp["run"]["score_id"], tmp_path / "rep")
    # verify recomputes with default resamples; write_report used defaults too
    assert verify(db, "golden-run", exp["run"]["score_id"], tmp_path / "rep") == []
    html = (tmp_path / "rep" / "index.html").read_text(encoding="utf-8")
    assert "Gemini" in html and "Pooled WER" in html
