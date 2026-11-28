"""Concurrency probe: can a vendor account take pass-2 load (8 live calls at once, ~35 new/min)?

  uv run python scripts/concurrency_probe.py speechmatics-enhanced-eu assemblyai-u36pro-rt-eu

Per model: WAVES waves of N sessions started together, back to back (default 3 x 8 = 24 sessions
in ~1 min). Uses the public pipecat-public-20 English clips (no private audio). Prints ok/error per
wave and the peak number of ok sessions open at once; never prints keys or transcripts.
Cost: ~24 short clips per model, a few cents.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from asr_bench.datasets.audio import read_pcm16  # noqa: E402
from asr_bench.datasets.manifest import read_manifest  # noqa: E402
from asr_bench.pipeline import vad_pool  # noqa: E402
from asr_bench.pipeline.session import SessionSpec, run_session  # noqa: E402
from asr_bench.runner import load_model_config, resolve_for_lang  # noqa: E402

DS = ROOT / "data" / "pipecat-public-20"


def peak(iv):
    ev = sorted([(a, 1) for a, b in iv] + [(b, -1) for a, b in iv])
    cur = mx = 0
    for _, d in ev:
        cur += d
        mx = max(mx, cur)
    return mx


async def probe(key: str, n: int, waves: int, samples):
    m = resolve_for_lang(load_model_config(key), "en")
    print(f"\n== {key}: {waves} waves x {n} at once")
    oks, allc = [], Counter()

    async def one(s):
        pcm, sr = read_pcm16(DS / s.audio["native"])
        spec = SessionSpec(s.id, "native", pcm, sr, s.vad["native"].final_stop_s, s.reference)
        r = await run_session(m, spec)
        t = r["timestamps"] or {}
        return r["status"], (r["error"] or "")[:160], t.get("session_start_ns"), t.get("session_end_ns")

    for w in range(waves):
        batch = [samples[(w * n + i) % len(samples)] for i in range(n)]
        res = await asyncio.gather(*(one(s) for s in batch))
        c = Counter(r[0] for r in res)
        allc.update(c)
        oks += [(r[2], r[3]) for r in res if r[0] == "ok" and r[2] and r[3]]
        print(f"  wave {w + 1}: {dict(c)}")
        for err, k in Counter(r[1] for r in res if r[0] != "ok").items():
            print(f"     {k} x {err}")
    print(f"  total {dict(allc)}; peak ok sessions open at once: {peak(oks)}")
    return allc


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--waves", type=int, default=3)
    a = ap.parse_args()
    samples = [s for s in read_manifest(DS / "manifest.jsonl") if s.duration_s >= 3][:24]
    await asyncio.to_thread(vad_pool.start, None, [(16000, 0.2, a.n + 2)])
    try:
        for k in a.models:
            await probe(k, a.n, a.waves, samples)
    finally:
        vad_pool.stop()


if __name__ == "__main__":
    asyncio.run(main())
