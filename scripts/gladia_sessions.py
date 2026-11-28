"""Gladia live sessions: list them, and clear sessions stuck in "processing".

Why (2026-11-24, run 20261124T110708Z-a32c18): Gladia stalled server-side and our client hung up
early, leaving 30 sessions "processing"; each held one of the account's 30 concurrent-session
slots (likely for up to 3 h), so every new session got 429. Deleting a stuck session frees its slot
but also deletes its audio and transcript on Gladia's side (our own copy stays in our DB).

  uv run python scripts/gladia_sessions.py list                      # read-only, free
  uv run python scripts/gladia_sessions.py clear --older-than-min 10 # dry run: shows what it would delete
  uv run python scripts/gladia_sessions.py clear --older-than-min 10 --yes   # deletes (ask the user first)

Only sessions in status "processing" created more than --older-than-min minutes ago are touched,
so a session that is genuinely running is never deleted. Prints ids, ages and HTTP status codes;
never the key or transcripts. Reads GLADIA_API_KEY from .env.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from datetime import datetime, timezone

API = "https://api.gladia.io/v2/live"


def _age_min(created_at: str, now: datetime) -> float:
    t = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    return (now - t).total_seconds() / 60


def list_sessions(http, key: str, status: str | None = None, limit: int = 100) -> list[dict]:
    params = {"limit": limit}
    if status:
        params["status"] = status
    r = http.get(API, params=params, headers={"x-gladia-key": key}, timeout=20)
    r.raise_for_status()
    j = r.json()
    return j.get("items", j if isinstance(j, list) else [])


def stuck(items: list[dict], older_than_min: float, now: datetime) -> list[dict]:
    return [i for i in items if i.get("status") == "processing"
            and _age_min(i["created_at"], now) >= older_than_min]


def clear(http, key: str, older_than_min: float, yes: bool, now: datetime | None = None,
          out=print) -> dict:
    now = now or datetime.now(timezone.utc)
    targets = stuck(list_sessions(http, key, status="processing"), older_than_min, now)
    out(f"{len(targets)} session(s) processing for >= {older_than_min:g} min")
    res = Counter()
    for i in targets:
        age = _age_min(i["created_at"], now)
        if not yes:
            out(f"  would delete {i['id']}  created {i['created_at']}  ({age:.0f} min)")
            res["dry_run"] += 1
            continue
        r = http.delete(f"{API}/{i['id']}", headers={"x-gladia-key": key}, timeout=20)
        out(f"  delete {i['id']}  ({age:.0f} min): HTTP {r.status_code}")
        res["deleted" if r.ok else f"http_{r.status_code}"] += 1
    if not yes and targets:
        out("dry run: nothing deleted. Re-run with --yes to delete (ask the user first).")
    return dict(res)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="count sessions by status (read-only)")
    c = sub.add_parser("clear", help="delete sessions stuck in processing (dry run without --yes)")
    c.add_argument("--older-than-min", type=float, default=10.0)
    c.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)

    import requests
    from dotenv import load_dotenv
    load_dotenv(".env")
    key = os.environ.get("GLADIA_API_KEY", "")
    if not key:
        print("GLADIA_API_KEY is not set in .env")
        return 2
    if a.cmd == "list":
        now = datetime.now(timezone.utc)
        items = list_sessions(requests, key)
        print("last", len(items), "sessions by status:", dict(Counter(i.get("status") for i in items)))
        proc = list_sessions(requests, key, status="processing")
        if proc:
            ages = sorted(_age_min(i["created_at"], now) for i in proc)
            print(f"processing: {len(proc)} (ages {ages[0]:.0f}-{ages[-1]:.0f} min)")
        return 0
    clear(requests, key, a.older_than_min, a.yes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
