"""`calibrate` [D27] and load feasibility [D28].

Runs the real pipeline (pacing, live VAD, adapters, sockets) against the local
mock with a FIXED reply delay, at each concurrency level, and checks that what
the harness measures equals what the mock did:

  streaming  from_finalize_ms  (last final - finalize sent)       expect = delay
  batch      request_ms        (response done - request sent)     expect = delay (+ localhost upload)

Pass = |error| P95 <= 5 ms at every level, event-loop lag P99 <= 5 ms.
Reported, not failed: VAD detection lag (chunk + window quantization, present in
production too) and pacing slip. It proves harness overhead only; it says
nothing about any vendor.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ..adapters.base import build
from ..adapters.mock_server import MockBehaviour, MockProcess
from ..clock import now_ns
from ..datasets.audio import read_pcm16
from ..datasets.manifest import read_manifest
from ..load.scheduler import open_loop
from ..load.sysmon import SysMon
from ..metrics import latency as L
from ..pipeline.session import SessionSpec, run_session

ROOT = Path(__file__).resolve().parents[3]
TOL_MS = 5.0


class _NullStore:
    def put(self, *a, **k):
        pass


async def calibrate(config_path: Path) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    ddir = ROOT / cfg["dataset"]
    samples = [s for s in read_manifest(ddir / "manifest.jsonl")
               if not s.metadata.get("latency_unusable")][: cfg.get("limit", 10)]
    delay = float(cfg.get("delay_s", 0.15))
    srv = MockProcess(MockBehaviour(delay_s=delay), {s.id: s.reference for s in samples})
    pcm = {s.id: read_pcm16(ddir / s.audio["native"]) for s in samples}
    models = [
        {"key": "cal-stream", "mode": "streaming", "adapter": "mock_stream", "url": srv.ws_url,
         "forced_endpoint": True},
        {"key": "cal-batch", "mode": "batch", "adapter": "openai_batch", "base_url": srv.http_url,
         "model": "m", "extra_headers": {"X-Mock-Sample": "{sample_id}"}},
    ]
    from ..pipeline import vad_pool
    await asyncio.to_thread(vad_pool.start, None,
                            [(samples[0].sample_rate["native"], 0.2, int(max(cfg.get("levels", [1]))) + 4)])
    out = {"utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
           "delay_ms": delay * 1000, "tolerance_ms": TOL_MS, "levels": [], "pass": True}
    for m in models:
        shared = build(m) if m["mode"] == "batch" else None
        if shared:  # warm the connection pool once, like a real run
            s0 = samples[0]
            await run_session(m, _spec(s0, pcm, cfg), adapter=shared)
        for level in cfg.get("levels", [1, 8, 32]):
            n = max(int(cfg.get("sessions_min", 30)), int(level * 3))
            items = list(itertools.islice(itertools.cycle(samples), n))
            mon = SysMon(_NullStore(), "calibrate")
            mon.start()
            results = []

            async def one(s):
                mon.active += 1
                try:
                    r = await run_session(m, _spec(s, pcm, cfg), adapter=shared)
                finally:
                    mon.active -= 1
                results.append(r)
            if level <= 1:
                for s in items:
                    await one(s)
            else:
                mean_s = sum(s.vad["native"].final_stop_s for s in samples) / len(samples)
                mean_s += (cfg.get("drain_quiet_s", 0.5) + 0.7) if m["mode"] == "streaming" else 0.5
                arr = open_loop(n, level, mean_s, seed=7, ramp_s=0, cool_s=0)
                t0, tasks = now_ns(), []
                for a in arr:
                    d = t0 + int(a.t_s * 1e9) - now_ns()
                    if d > 0:
                        await asyncio.sleep(d / 1e9)
                    tasks.append(asyncio.create_task(one(items[a.index])))
                await asyncio.gather(*tasks)
            v = await mon.stop()
            errs, vadlag, slips, bad = [], [], [], 0
            peak = 0
            for r in results:
                if r["status"] != "ok":
                    bad += 1
                    continue
                lat = L.compute(m["mode"], r["timestamps"], r["events"])
                meas = lat["from_finalize_ms"] if m["mode"] == "streaming" else lat["request_ms"]
                errs.append(meas - delay * 1000)
                if lat["vad_detect_lag_ms"] is not None:
                    vadlag.append(lat["vad_detect_lag_ms"])
                slips.append(r["timestamps"].get("slip_p99_ms", 0))
            abs95 = L.percentile([abs(e) for e in errs], 95)
            ok = (abs95 is not None and abs95 <= TOL_MS and v["valid"] and bad == 0)
            out["pass"] &= ok
            out["levels"].append({
                "model": m["key"], "level": level, "sessions": n, "failed": bad,
                "error_ms_p50": _r(L.percentile(errs, 50)), "abs_error_ms_p95": _r(abs95),
                "abs_error_ms_max": _r(max((abs(e) for e in errs), default=None)),
                "vad_detect_lag_ms_p50": _r(L.percentile(vadlag, 50)),
                "vad_detect_lag_ms_p99": _r(L.percentile(vadlag, 99)),
                "slip_p99_ms_max": _r(max(slips, default=None)),
                "loop_lag_p99_ms": _r(v["loop_lag_p99_ms"]), "cpu_mean": _r(v["cpu_mean"]),
                "pass": ok})
        if shared:
            await shared.aclose()
    srv.stop()
    vad_pool.stop()
    out["vad_workers"] = "process pool"
    dest = ROOT / "results" / f"calibration-{out['host']}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _spec(s, pcm, cfg):
    data, sr = pcm[s.id]
    return SessionSpec(s.id, "native", data, sr, s.vad["native"].final_stop_s, s.reference,
                       0.2, 20, float(cfg.get("drain_quiet_s", 0.5)))


def _r(x, nd=2):
    return None if x is None else round(float(x), nd)
