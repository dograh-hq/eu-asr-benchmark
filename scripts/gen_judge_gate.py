"""Regenerate data/judge_gate/<lang>.jsonl (free, offline, deterministic).

    python scripts/gen_judge_gate.py            # every gate language
    python scripts/gen_judge_gate.py de fr      # just these

Labels come from construction (see src/asr_bench/judge/gate_data.py). After a
change, bump gate_data.GATE_VERSION: stored gate results stop validating the
judge until `asr-bench judge-gate` is re-run on the new files.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asr_bench.judge import gate_data  # noqa: E402


def main(langs: list[str]) -> None:
    for lang in langs or gate_data.GATE_LANGS:
        p = gate_data.write(lang)
        c = Counter(r["label"] for r in gate_data.load(lang))
        print(f"{lang}: {c['equivalent']} equivalent + {c['different']} different -> {p}")


if __name__ == "__main__":
    main(sys.argv[1:])
