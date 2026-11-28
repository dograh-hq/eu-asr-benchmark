"""Build the golden replay fixture [D14]. Re-run only when the schema or scorer changes.

    uv run python tests/golden/make_golden.py

Creates tests/fixtures/mini (4 public samples, CC-BY-4.0 pipecat-ai/stt-benchmark-data)
and tests/golden/{golden.sqlite, expected.json}. The test re-aggregates the stored raw
timestamps and must reproduce expected.json exactly.

Scripted outcomes (mock overrides, per sample):
  ok          plain reply
  two_seg     reply split into two final segments (append assembly)
  rate429     HTTP 429 / WS error
  timeout     no reply (streaming: no final within 5 s; batch: request timeout)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from asr_bench import runner  # noqa: E402
from asr_bench.adapters.mock_server import MockBehaviour, MockServer  # noqa: E402
from asr_bench.datasets.manifest import dataset_hash, read_manifest, write_manifest  # noqa: E402
from asr_bench.pipeline import loop  # noqa: E402
from asr_bench.report.aggregate import aggregate  # noqa: E402
from asr_bench.scoring import score_run  # noqa: E402

SRC = ROOT / "data" / "pipecat-public-20"
MINI = ROOT / "tests" / "fixtures" / "mini"
GOLD = ROOT / "tests" / "golden"
RESAMPLES = 200


def build_mini():
    samples = read_manifest(SRC / "manifest.jsonl")
    single = [s for s in samples if len(s.vad["native"].segments) == 1]
    multi = [s for s in samples if len(s.vad["native"].segments) > 1]
    pick = sorted(single, key=lambda s: s.duration_s)[:2] + sorted(multi, key=lambda s: s.duration_s)[:2]
    if MINI.exists():
        shutil.rmtree(MINI)
    for s in pick:
        for c, rel in s.audio.items():
            (MINI / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(SRC / rel, MINI / rel)
    write_manifest(MINI / "manifest.jsonl", pick)
    src_info = json.loads((SRC / "dataset.json").read_text())
    h = dataset_hash(MINI, pick, src_info["params"])
    (MINI / "dataset.json").write_text(json.dumps({"name": "mini", "hash": h, "n": len(pick),
                                                   "params": src_info["params"]}, indent=2))
    return pick


def main():
    pick = build_mini()
    roles = ["ok", "two_seg", "rate429", "timeout"]
    ov = {}
    for s, role in zip(pick, roles):
        if role == "two_seg":
            words = s.reference.split()
            ov[s.id] = {"segments": [" ".join(words[: len(words) // 2]), " ".join(words[len(words) // 2:])]}
        elif role == "rate429":
            ov[s.id] = {"outcome": "429"}
        elif role == "timeout":
            ov[s.id] = {"outcome": "timeout"}
    srv = MockServer(MockBehaviour(delay_s=0.12, overrides=ov),
                     {s.id: s.reference for s in pick}).start()
    for f in GOLD.glob("golden.sqlite*"):
        f.unlink()
    rc = runner.RunConfig(name="golden", dataset=str(MINI), models=["mock-stream", "mock-batch"],
                          conditions=["native", "tel8k"], levels=[1], drain_quiet_s=0.5,
                          db=str(GOLD / "golden.sqlite"), warmup=False)
    p = runner.plan(rc, {"MOCK_WS": srv.ws_url, "MOCK_HTTP": srv.http_url})
    # batch timeout must fire inside the test budget
    for m in p.models:
        m["timeouts"]["batch_request_s"] = 3.0
    run_id = loop.run(runner.execute(p, run_id="golden-run"))
    sid = score_run(GOLD / "golden.sqlite", run_id)
    agg = aggregate(GOLD / "golden.sqlite", run_id, sid, resamples=RESAMPLES)
    (GOLD / "expected.json").write_text(json.dumps(agg, indent=2, sort_keys=True))
    (GOLD / "roles.json").write_text(json.dumps({s.id: r for s, r in zip(pick, roles)}, indent=2))
    srv.stop()
    print("golden:", run_id, sid)


if __name__ == "__main__":
    main()
