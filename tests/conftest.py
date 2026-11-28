from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="session")
def mini_dataset():
    d = FIX / "mini"
    if not (d / "manifest.jsonl").exists():
        pytest.skip("fixture dataset missing; run tests/golden/make_golden.py")
    return d


@pytest.fixture(autouse=True)
def _haiku_first_judge_ladder(monkeypatch):
    """Tests exercise the judge ladder mechanism (try the first model, escalate a language to the
    next on a gate fail), not the production choice of judge. Pin the ladder to Haiku then Sonnet
    so a config decision (2026-11-24: Sonnet first) does not change what the tests check."""
    from asr_bench.judge import multilingual, semantic_wer
    real = semantic_wer.load_judge_config

    def pinned():
        cfg = real()
        for sec in ("english", "multilingual"):
            if sec in cfg:
                cfg[sec]["models"] = ["claude-haiku-5-5", "claude-sonnet-5-5"]
        return cfg
    monkeypatch.setattr(semantic_wer, "load_judge_config", pinned)
    monkeypatch.setattr(multilingual, "load_judge_config", pinned)


@pytest.fixture(autouse=True)
def _empty_judge_gate_results(monkeypatch, tmp_path_factory):
    """Real judge-gate results in results/judge-gate (on the server after real gate runs)
    must not change which judge model a test picks. Start every test from an empty gate
    results dir; tests that need gate files patch gate.results_dir themselves."""
    from asr_bench.judge import gate
    d = tmp_path_factory.mktemp("judge-gate")
    monkeypatch.setattr(gate, "results_dir", lambda cfg=None: d)
