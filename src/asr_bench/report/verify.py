"""`verify`: recompute the aggregate from SQLite and diff it with the saved JSON [D14].

Any difference means the report and the database disagree (a stale report, a
scoring change, or a bug in the aggregation path).
"""
from __future__ import annotations

import json
from pathlib import Path

from .aggregate import aggregate


def _diff(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'saved' if k in a else 'recomputed'}")
            else:
                out += _diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _diff(x, y, f"{path}[{i}]")]
    if isinstance(a, float) and isinstance(b, float):
        return [] if abs(a - b) <= 1e-9 else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def verify(db: Path, run_id: str, score_id: str | None = None, report_dir: Path | None = None) -> list[str]:
    report_dir = report_dir or Path(db).parent / f"report-{run_id}"
    saved = json.loads((report_dir / "aggregate.json").read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(aggregate(db, run_id, score_id or saved["run"]["score_id"]),
                                  sort_keys=True))
    return _diff(saved, fresh)
