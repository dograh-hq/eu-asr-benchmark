"""Run orchestration: models x languages x conditions x levels x repeats -> SQLite.

    run config ──► resolve model configs per language (config_id) ──► project cost ──► gate
        ──► netcheck ──► NetSampler thread (net_samples, every interval_s)
        ──► for each level/repeat: ONE interleaved block over every lane
               (lane = Unit (model x language) x condition, plus the control vendor)
               warm-up session per unit (phase=warmup, excluded)
               block_schedule(): every unit's sessions merged on one timeline
               sessions ──► Store (writer thread); failures also ──► session_evidence
               flush + row-count assertion, sysmon validity
        ──► runs row (validity, network, instance, clock)

Interleaving [why]: model-after-model scheduling puts each vendor in its own
wall-clock slot, so a network blip during one vendor's slot looks exactly like
that vendor's outage. Interleaved, every vendor shares the same window, and the
control vendor and the neutral-host samples share it too (attribution.py).

    level 1 (closed)   one session at a time globally; rounds of one session per
                       unit, unit order shuffled per round (seeded). Per model
                       this is still closed-loop concurrency 1.
    level > 1 (open)   every unit gets its own Poisson arrivals at
                       level / mean_session_s (the per-model open-loop load is
                       unchanged), all starting at the same t0, merged by time.
                       The machine therefore carries units x level streams.
    samples            every lane of one language runs the same samples; each lane
                       has its own seeded order, so one sample is not sent to every
                       model at the same moment (a blip would look like a bad clip).
                       Rounds at level 1 skip lanes that ran out (languages differ
                       in sample counts).
    control            optional mock vendor with known behaviour, `share` of the
                       ranked sessions spread evenly over the block; stored with
                       role=control in its config (own config_id), never ranked.
    interleave: false  restores the old model-after-model order (one block per lane).
    parallel_models    opt-in, default off. Level N means N calls in flight PER MODEL
                       (vendor), all models side by side: each model runs a closed
                       loop of N workers over its own share of the seeded level-1
                       schedule (its lanes = languages x conditions, in the same
                       round order as the serial run). Machine load = N x models
                       (+1 control); a model never has more than N in flight.
                       Closed, not open loop: a Poisson open loop cannot promise
                       "never more than N", and at rate N/mean a capped queue
                       degenerates into N workers anyway. At N > 1 a model's first
                       N sessions are phase ramp and its last N cooldown (excluded
                       from latency, like open-loop ramp/cooldown); level 1 is all
                       sustain, as before. Shared across models: the cost cap
                       (checked before every session start, so overshoot is at most
                       N in-flight calls per model), the SysMon (event-loop lag is
                       a property of the one loop) and the store. Warm-ups run per
                       model, one at a time, before its workers start. A model that
                       is slow or fails only delays itself; a harness exception in
                       one model is recorded in validity (run INVALID) and the
                       others go on. Control sessions keep their place in the
                       schedule: one fires once as many ranked sessions have
                       finished as precede it. Flag off: unchanged (level N = an
                       open loop of N per model x language lane).

Languages: a model config with a `languages:` map is resolved once per language
present in the dataset ({dataset lang: vendor value}, "*" = any). The vendor
value is written into params[language_param] and the resolved config records
`lang`, so each language gets its own config_id and its own report row; the map
itself is dropped, so adding a language never changes another language's id.
A language the map lacks is N/A for that model (listed, never run, never a
failure). Configs without a map run every sample unchanged (all English configs).
"""
from __future__ import annotations

import asyncio
from collections import deque
import json
import math
import platform
import random
import socket
import ssl
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, Field

from .adapters.base import build
from .clock import clock_info, now_ns
from .datasets.audio import read_pcm16
from .datasets.manifest import Sample, read_manifest
from .load.netprobe import NetSampler
from .load.scheduler import open_loop
from .load.sysmon import SysMon
from .metrics.cost import session_cost, estimate_cost
from .pipeline.session import SessionSpec, run_session
from .storage import Store, canonical_json, config_id, gz

ROOT = Path(__file__).resolve().parents[2]


class LoadCfg(BaseModel):
    ramp_s: float | None = None
    cool_s: float | None = None
    seed: int = 1234
    max_inflight: int | None = None


class LevelOverride(BaseModel):
    """Narrow one concurrency level, e.g. pass 2 (level 8) measures speed only:
    phone-line audio and 75 sentences per language are enough for its percentiles."""
    conditions: list[str] | None = None   # subset of the run's conditions; None = all
    per_lang: int | None = None           # sentences per language; None = all


def level_samples(samples: list[Sample], per_lang: int | None, seed: int) -> list[Sample]:
    """Per language, the first per_lang samples in a seeded order (the same subset for
    every model and condition); the input order is kept. None = every sample."""
    if not per_lang:
        return list(samples)
    by_lang: dict[str, list[Sample]] = {}
    for s in samples:
        by_lang.setdefault(s.lang, []).append(s)
    keep: set[str] = set()
    for ss in by_lang.values():
        order = sorted(ss, key=lambda x: (random.Random(f"{seed}:level-subset:{x.id}").random(), x.id))
        keep.update(x.id for x in order[:per_lang])
    return [s for s in samples if s.id in keep]


class ControlCfg(BaseModel):
    """A mock vendor with known behaviour, run throughout: harness trouble shows up on it."""
    model: str = "mock-stream"      # a configs/models key whose hosting is local-mock
    share: float = 0.05             # control sessions per ranked session, spread evenly
    mock: dict | None = None        # behaviour of the control's own local mock (cli starts it)


class NetProbeCfg(BaseModel):
    interval_s: float = 5.0
    timeout_s: float = 5.0
    neutral: str | None = "https://www.cloudflare.com"   # no vendor controls it
    model_hosts: bool = True


class RunConfig(BaseModel):
    name: str
    dataset: str
    models: list[str]
    conditions: list[str] = ["native", "tel8k"]
    levels: list[float] = [1]
    repeats: int = 1
    limit: int | None = None
    sample_ids: list[str] | None = None
    stop_secs: float = 0.2
    chunk_ms: int = 20
    drain_quiet_s: float = 2.0
    max_usd: float = 0.0
    warmup: bool = True
    db: str = "results/bench.sqlite"
    load: LoadCfg = Field(default_factory=LoadCfg)
    mock: dict | None = None        # start a local mock server with these behaviours
    retries: int = 0
    interleave: bool = True
    parallel_models: bool = False   # level 1: each model's closed loop runs side by side
    control: ControlCfg | None = None
    network_probe: NetProbeCfg | None = Field(default_factory=NetProbeCfg)
    level_overrides: dict[float, LevelOverride] = {}

    def level_conditions(self, level: float) -> list[str]:
        o = self.level_overrides.get(float(level))
        if o is None or not o.conditions:
            return list(self.conditions)
        bad = set(o.conditions) - set(self.conditions)
        if bad:
            raise ValueError(f"level_overrides[{level:g}].conditions not in conditions: {sorted(bad)}")
        return [c for c in self.conditions if c in o.conditions]

    def level_per_lang(self, level: float) -> int | None:
        o = self.level_overrides.get(float(level))
        return None if o is None else o.per_lang

    @classmethod
    def load_file(cls, path: Path) -> "RunConfig":
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_model_config(key: str, subst: dict | None = None) -> dict:
    p = ROOT / "configs" / "models" / f"{key}.yaml"
    text = p.read_text(encoding="utf-8")
    for k, v in (subst or {}).items():
        text = text.replace("${" + k + "}", str(v))
    cfg = yaml.safe_load(text)
    cfg["key"] = key
    cfg.setdefault("timeouts", {})
    cfg["timeouts"] = {"connect_s": 10.0, "final_after_speech_end_s": 5.0,
                       "batch_request_s": 30.0, **cfg["timeouts"]}
    return cfg


def resolve_for_lang(m: dict, lang: str) -> dict | None:
    """The model config to use for one language, or None if unsupported (N/A)."""
    langs = m.get("languages")
    if langs is None:
        return m
    value = langs.get(lang, langs.get("*"))
    if value is None:
        return None
    r = {k: v for k, v in m.items() if k != "languages"}
    param = r.pop("language_param", "language")
    r["params"] = {**(r.get("params") or {}), param: value}
    r["lang"] = lang
    return r


@dataclass
class Unit:
    """One resolved model config and the samples it runs on."""
    model: dict
    samples: list[Sample]


def instance_info() -> dict:
    import psutil
    return {"host": socket.gethostname(), "os": platform.platform(), "python": sys.version.split()[0],
            "cpus": psutil.cpu_count(), "mem_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "machine": platform.machine()}


async def netcheck(url: str, n: int = 20) -> dict:
    u = urlparse(url)
    port = u.port or (443 if u.scheme in ("https", "wss") else 80)
    tls = u.scheme in ("https", "wss")
    tcp, hs = [], []
    for _ in range(n):
        t0 = now_ns()
        try:
            if tls:
                r, w = await asyncio.wait_for(asyncio.open_connection(
                    u.hostname, port, ssl=ssl.create_default_context(),
                    server_hostname=u.hostname), 10)
            else:
                r, w = await asyncio.wait_for(asyncio.open_connection(u.hostname, port), 10)
        except Exception as e:
            return {"url": url, "error": f"{type(e).__name__}: {e}"}
        hs.append((now_ns() - t0) / 1e6)
        w.close()
        t1 = now_ns()
        r2, w2 = await asyncio.open_connection(u.hostname, port)
        tcp.append((now_ns() - t1) / 1e6)
        w2.close()
    med = lambda v: sorted(v)[len(v) // 2]
    return {"url": url, "tcp_connect_ms": med(tcp),
            ("tls_connect_ms" if tls else "connect_ms"): med(hs), "n": n}


def texts_for(rc: "RunConfig") -> dict[str, str]:
    """Reference texts, handed to the local mock so it can echo them."""
    ddir = (ROOT / rc.dataset) if not Path(rc.dataset).is_absolute() else Path(rc.dataset)
    return {s.id: s.reference for s in read_manifest(ddir / "manifest.jsonl")}


def endpoint_url(cfg: dict) -> str | None:
    return cfg.get("url") or cfg.get("base_url")


@dataclass
class Plan:
    rc: RunConfig
    dataset_dir: Path
    dataset_hash: str
    samples: list[Sample]
    models: list[dict]
    projected_usd: float | None
    audio_minutes: float
    units: list[Unit] = None
    unsupported: list[dict] = None       # [{model, lang, samples}] shown as N/A
    control: dict | None = None          # resolved control model config (role=control), or None

    @property
    def languages(self) -> list[str]:
        return sorted({s.lang for s in self.samples})


def plan(rc: RunConfig, subst: dict | None = None, control_subst: dict | None = None) -> Plan:
    ddir = (ROOT / rc.dataset) if not Path(rc.dataset).is_absolute() else Path(rc.dataset)
    info = json.loads((ddir / "dataset.json").read_text(encoding="utf-8"))
    samples = [s for s in read_manifest(ddir / "manifest.jsonl")
               if not s.metadata.get("latency_unusable")]
    if rc.sample_ids:
        keep = set(rc.sample_ids)
        samples = [s for s in samples if s.id in keep]
    if rc.limit:
        samples = samples[: rc.limit]
    models = [load_model_config(k, subst) for k in rc.models]
    by_lang: dict[str, list[Sample]] = {}
    for s in samples:
        by_lang.setdefault(s.lang, []).append(s)
    units, unsupported = [], []
    for m in models:
        if m.get("languages") is None:
            units.append(Unit(m, samples))
            continue
        for lang in sorted(by_lang):
            r = resolve_for_lang(m, lang)
            if r is None:
                unsupported.append({"model": m["key"], "lang": lang, "samples": len(by_lang[lang])})
            else:
                units.append(Unit(r, by_lang[lang]))
    usd, minutes, unknown = 0.0, 0.0, False
    for u in units:
        c, mins = estimate_cost(rc, u.samples, [u.model])
        minutes += mins
        if c is None:
            unknown = True
        else:
            usd += c
    control = None
    if rc.control is not None and rc.control.share > 0:
        control = load_model_config(rc.control.model, control_subst or subst)
        if control.get("hosting") != "local-mock":
            raise SystemExit(f"control model {rc.control.model!r} must be a local mock "
                             f"(hosting: local-mock): its behaviour has to be known")
        control["role"] = "control"     # own config_id: never collides with a ranked model
    return Plan(rc, ddir, info["hash"], samples, models, None if unknown else usd, minutes,
                units, unsupported, control)


# ------------------------------------------------------------------ schedule
CONTROL = -1          # Job.unit for a control-vendor session


@dataclass
class Job:
    unit: int         # index into units, or CONTROL
    sample: Sample
    cond: str
    t_s: float        # scheduled offset from block start (0 at level 1: back to back)
    phase: str


def _seed(*parts) -> int:
    return random.Random(":".join(str(p) for p in parts)).randrange(2**31)


def unit_order(samples: list[Sample], seed: int, rep: int, key: str, cond: str,
               interleave: bool = True) -> list[Sample]:
    """Same samples for every unit; interleaved units each get their own seeded order."""
    order = list(samples)
    if interleave:
        random.Random(f"{seed}:{rep}:{key}:{cond}").shuffle(order)
    else:
        random.Random(seed + rep).shuffle(order)     # legacy order
    return order


def control_picks(samples: list[Sample], conditions: list[str], n_ranked: int, share: float,
                  seed: int, rep: int) -> list[tuple[Sample, str]]:
    """ceil(share x ranked) control sessions, at most one per (sample, condition)."""
    if share <= 0 or n_ranked == 0:
        return []
    pool = [(s, c) for c in conditions for s in samples]
    random.Random(f"{seed}:{rep}:control").shuffle(pool)
    n = min(len(pool), max(1, math.ceil(share * n_ranked)))
    return pool[:n]


def _lane_id(m: dict, cond: str) -> str:
    return f"{m['key']}:{m['lang']}:{cond}" if "lang" in m else f"{m['key']}:{cond}"


def block_schedule(rc: RunConfig, lanes: list[tuple[dict, str, list[Sample]]],
                   samples: list[Sample], level: float, rep: int,
                   with_control: bool) -> list[Job]:
    """Every lane's sessions for one (level, repeat) on one timeline. Pure and seeded.

    lanes: (resolved model config, condition, the samples that lane runs).
    samples: the pool control sessions are drawn from (the whole run)."""
    seed = rc.load.seed
    orders = [unit_order(ss, seed, rep, _lane_id(m, c), "", rc.interleave)
              if rc.interleave else unit_order(ss, seed, rep, m["key"], c, False)
              for m, c, ss in lanes]
    n = max((len(o) for o in orders), default=0)
    n_ranked = sum(len(o) for o in orders)
    ctrl = (control_picks(samples, rc.conditions, n_ranked, rc.control.share, seed, rep)
            if with_control and rc.control is not None else [])
    if level <= 1:
        jobs: list[Job] = []
        for i in range(n):
            us = [u for u in range(len(lanes)) if i < len(orders[u])]
            random.Random(f"{seed}:{rep}:round:{i}").shuffle(us)
            jobs += [Job(u, orders[u][i], lanes[u][1], 0.0, "sustain") for u in us]
        # control sessions evenly through the sequence (insert from the back)
        pos = [int((k + 0.5) * len(jobs) / len(ctrl)) for k in range(len(ctrl))] if ctrl else []
        for k in reversed(range(len(ctrl))):
            s, c = ctrl[k]
            jobs.insert(pos[k], Job(CONTROL, s, c, 0.0, "control"))
        return jobs
    jobs = []
    for u, (m, cond, _) in enumerate(lanes):
        est = _mean_session_s(m, orders[u], cond, rc)
        useed = _seed(seed, rep, _lane_id(m, cond)) if rc.interleave else seed + rep
        for a in open_loop(len(orders[u]), level, est, useed, rc.load.ramp_s, rc.load.cool_s):
            jobs.append(Job(u, orders[u][a.index], cond, a.t_s, a.phase))
    end = max((j.t_s for j in jobs), default=0.0)
    for k, (s, c) in enumerate(ctrl):
        jobs.append(Job(CONTROL, s, c, (k + 0.5) / len(ctrl) * end, "control"))
    jobs.sort(key=lambda j: (j.t_s, j.unit))
    return jobs


def level_lanes(rc: RunConfig, lanes: list[tuple[dict, str, list[Sample]]],
                level: float) -> list[tuple[dict, str, list[Sample]]]:
    conds = set(rc.level_conditions(level))
    return [l for l in lanes if l[1] in conds]


def level_concurrency(rc: RunConfig, lanes: list[tuple[dict, str, list[Sample]]],
                      level: float) -> int:
    """Ranked sessions in flight on the machine at one level, without the control vendor.
    For the serial open-loop levels this is the mean; Poisson arrivals scatter around it.

        parallel_models            level x models with a lane at this level (closed loops:
                                   each model never has more than `level` in flight)
        level 1, serial            1
        level > 1, interleaved     level x lanes (every lane is its own open loop)
        level > 1, not interleaved level (one lane at a time)"""
    ls = level_lanes(rc, lanes, level)
    if not ls:
        return 0
    if rc.parallel_models and rc.interleave:
        return per_model_level(level) * len({m["key"] for m, _, _ in ls})
    if level <= 1:
        return 1
    return math.ceil(level) * (len(ls) if rc.interleave else 1)


def per_model_level(level: float) -> int:
    """Sessions each model keeps in flight with parallel_models."""
    return max(1, math.ceil(level))


def per_model_phases(jobs: list[Job], model_of, n: int) -> None:
    """Closed loop of n workers per model: its first n sessions start together (ramp) and
    its last n run while the model's queue drains below n (cooldown); the latency cohort
    is the rest (sustain). n = 1 (level 1) keeps every session in sustain, as before."""
    if n <= 1:
        return
    by: dict[str, list[Job]] = {}
    for j in jobs:
        if j.unit != CONTROL:
            by.setdefault(model_of(j), []).append(j)
    for js in by.values():
        for i, j in enumerate(js):
            j.phase = "ramp" if i < n else ("cooldown" if i >= len(js) - n else "sustain")


def vad_warm(rc: RunConfig, lanes: list[tuple[dict, str, list[Sample]]],
             samples: list[Sample]) -> list[tuple[int, float, int]]:
    """VAD analyzers to load before timing, per sample rate: the peak streams using that
    rate at any level, +1 control, +4 slack. Used with parallel_models only (the serial
    path keeps its old sizing, max level x every lane for every rate)."""
    rate_of = {c: {s.sample_rate[c] for s in samples} for c in rc.conditions}
    peak: dict[int, int] = {}
    for level in rc.levels:
        ls = level_lanes(rc, lanes, level)
        for sr in {r for _, c, _ in ls for r in rate_of[c]}:
            sub = [l for l in ls if sr in rate_of[l[1]]]
            peak[sr] = max(peak.get(sr, 0), level_concurrency(rc, sub, level))
    return [(sr, rc.stop_secs, n + 1 + 4) for sr, n in sorted(peak.items())]


async def closed_parallel(jobs: list[Job], one, model_of, warm: bool, over_cap,
                          on_warmed, per_model: int = 1) -> dict[str, dict]:
    """parallel_models: one closed loop of `per_model` workers per model, all side by side.

    jobs      the seeded level-1 block schedule (block_schedule at level 1), unchanged
    one       async one(job, phase): runs and stores one session
    model_of  job -> model key ("control" for the control vendor)
    over_cap  () -> True once the cost cap is reached (checked before every start)
    on_warmed called once, after every model has finished its warm-ups
    per_model workers per model = the level (1 at level 1, 8 at level 8)

    Each model's workers take its jobs in schedule order from one queue, one job each at
    a time, so the model never has more than `per_model` calls in flight. Warm-ups run
    first, one at a time per model. A control job fires once as many ranked sessions have
    finished as precede it in the schedule, so control sessions stay spread through the
    block (one at a time). An exception stops only that model; it is returned as `error`."""
    groups: dict[str, list[Job]] = {}
    ctrl: list[tuple[int, Job]] = []
    for j in jobs:
        if j.unit == CONTROL:
            ctrl.append((sum(len(g) for g in groups.values()), j))
        else:
            groups.setdefault(model_of(j), []).append(j)
    state = {"done": 0, "running": len(groups), "warming": len(groups) + bool(ctrl)}
    tick = asyncio.Event()
    stats: dict[str, dict] = {}

    def warmed():
        state["warming"] -= 1
        if state["warming"] == 0:
            on_warmed()

    def warm_jobs(js: list[Job]) -> list[Job]:
        seen, out = set(), []
        for j in js:                      # first scheduled session of each unit, once
            if j.unit not in seen:
                seen.add(j.unit)
                out.append(j)
        return out

    async def loop(name: str, js: list[Job], gate=None):
        st = stats[name] = {"sessions": 0, "warmups": 0, "budget_stop": False}
        t0 = now_ns()
        is_warm = True
        try:
            if warm:
                for j in warm_jobs([x for _, x in js] if gate else js):
                    if over_cap():
                        break
                    await one(j, "warmup")
                    st["warmups"] += 1
            is_warm = False
            warmed()
            if gate:                      # control: one at a time, at its place in the block
                for after, j in js:
                    while state["done"] < after and state["running"] > 0:
                        tick.clear()
                        await tick.wait()
                    if over_cap():
                        st["budget_stop"] = True
                        break
                    await one(j, j.phase)
                    st["sessions"] += 1
            else:
                queue = deque(js)

                async def worker():
                    while queue and "error" not in st:
                        if over_cap():
                            st["budget_stop"] = True
                            return
                        j = queue.popleft()
                        await one(j, j.phase)
                        st["sessions"] += 1
                        state["done"] += 1
                        tick.set()

                ws = [asyncio.create_task(worker()) for _ in range(min(per_model, len(js)))]
                for w in asyncio.as_completed(ws):
                    try:
                        await w
                    except Exception as e:    # first error stops this model's workers
                        st.setdefault("error", f"{type(e).__name__}: {e}")
        except Exception as e:            # harness bug: stop this loop only
            st["error"] = f"{type(e).__name__}: {e}"
        finally:
            if is_warm:
                warmed()
            if not gate:
                state["running"] -= 1
                tick.set()
            st["wall_s"] = round((now_ns() - t0) / 1e9, 3)

    await asyncio.gather(*(loop(k, js) for k, js in groups.items()),
                         *([loop("control", ctrl, gate=True)] if ctrl else []))
    return stats


# ------------------------------------------------------------------ execute
async def execute(p: Plan, run_id: str | None = None, mock_server=None,
                  progress=print) -> str:
    rc = p.rc
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]
    db = ROOT / rc.db if not Path(rc.db).is_absolute() else Path(rc.db)
    store = Store(db)
    store.put("runs", {"run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
                       "run_config": canonical_json(rc.model_dump()), "dataset_name": rc.dataset,
                       "dataset_hash": p.dataset_hash, "stop_secs": rc.stop_secs,
                       "instance": canonical_json(instance_info()),
                       "clock": canonical_json(clock_info()), "network": None,
                       "calibration": None, "validity": None, "status": "running"})
    for s in p.samples:
        store.put("samples", {"dataset_hash": p.dataset_hash, "sample_id": s.id,
                              "manifest": s.model_dump_json()})
    network = {}
    for m in p.models:
        url = endpoint_url(m)
        if url:
            network[m["key"]] = await netcheck(url)
            also = m.get("netcheck_also") or []
            if also:     # e.g. the vendor's US host, to show what the EU endpoint saves
                network[m["key"]]["also"] = [await netcheck(u) for u in also]
    # Live VAD runs in worker processes [D7]; load Silero there before timing starts.
    from .pipeline import vad_pool
    units = [(u.model, cond, u.samples) for u in p.units for cond in rc.conditions]  # lanes
    if rc.parallel_models:
        warm = vad_warm(rc, units, p.samples)
    else:
        peak = int(max(rc.levels)) * (len(units) if rc.interleave else 1) + 4
        warm = [(sr, rc.stop_secs, peak) for sr in
                {s.sample_rate[c] for s in p.samples for c in rc.conditions}]
    await asyncio.to_thread(vad_pool.start, None, warm)
    validity = {"levels": [], "budget_stop": False, "interleave": rc.interleave,
                **({"parallel_models": True} if rc.parallel_models else {}),
                "control": None if p.control is None else
                {"model": p.control["key"], "share": rc.control.share}}
    if p.unsupported:
        validity["unsupported"] = p.unsupported
    spent = 0.0
    pcm_cache: dict = {}

    def pcm_for(s: Sample, cond: str):
        k = (s.id, cond)
        if k not in pcm_cache:
            pcm_cache[k] = read_pcm16(p.dataset_dir / s.audio[cond])
        return pcm_cache[k]

    cids: dict[int, str] = {}                  # id(resolved config) -> config_id
    shared: dict[str, object] = {}
    for m in [u.model for u in p.units] + ([p.control] if p.control else []):
        cid = config_id({k: v for k, v in m.items()})
        cids[id(m)] = cid
        store.put("model_configs", {"config_id": cid, "key": m["key"], "config": canonical_json(m)})
        if m["mode"] == "batch" and cid not in shared:
            shared[cid] = build(m)

    def cid_of(m: dict) -> str:
        return cids[id(m)]

    sampler = None
    if rc.network_probe is not None:
        targets = []
        if rc.network_probe.neutral:
            targets.append(("neutral", rc.network_probe.neutral))
        if rc.network_probe.model_hosts:
            targets += [(m["key"], endpoint_url(m)) for m in p.models if endpoint_url(m)]
            if p.control and endpoint_url(p.control):
                targets.append(("control", endpoint_url(p.control)))
        sampler = NetSampler(store, run_id, targets, rc.network_probe.interval_s,
                             rc.network_probe.timeout_s).start()

    async def run_block(block_units: list[int], level: float, rep: int) -> None:
        nonlocal spent
        conds = set(rc.level_conditions(level))
        per_lang = rc.level_per_lang(level)
        block_units = [u for u in block_units if units[u][1] in conds]
        if not block_units:
            return
        sub = [(m, c, level_samples(ss, per_lang, rc.load.seed)) for m, c, ss in
               (units[u] for u in block_units)]
        parallel = rc.parallel_models and rc.interleave
        # parallel_models: every level is closed loops of `level` workers per model, fed in
        # the seeded round order of the level-1 schedule (same order as pass 1).
        jobs = block_schedule(rc, sub, p.samples, 1 if parallel else level, rep,
                              p.control is not None)
        for j in jobs:                              # back to global unit indices
            if j.unit != CONTROL:
                j.unit = block_units[j.unit]
        mon = SysMon(store, run_id)
        mon.level, mon.phase = level, "warmup"
        mon.start()
        before = store.written("results")
        completed: dict[str, int] = {}
        lock = asyncio.Lock()

        async def one(j: Job, phase: str):
            nonlocal spent
            m = p.control if j.unit == CONTROL else units[j.unit][0]
            cid, cond, s = cid_of(m), j.cond, j.sample
            pcm, sr = pcm_for(s, cond)
            spec = SessionSpec(s.id, cond, pcm, sr, s.vad[cond].final_stop_s,
                               s.reference, rc.stop_secs, rc.chunk_ms, rc.drain_quiet_s)
            mon.active += 1
            try:
                r = await run_session(m, spec, adapter=shared.get(cid))
            finally:
                mon.active -= 1
            cost = session_cost(m, r, spec)
            async with lock:
                spent += cost or 0.0
                ukey = "control" if j.unit == CONTROL else _lane_id(m, cond)
                completed[ukey] = completed.get(ukey, 0) + 1
            repeat = rep if phase != "warmup" else -1
            store.put("results", {
                "run_id": run_id, "config_id": cid, "sample_id": s.id,
                "condition": cond, "level": level, "repeat": repeat, "attempt": 0,
                "phase": phase, "status": r["status"], "error": r["error"],
                "http_status": r["http_status"], "text": r["text"],
                "endpoint_path": None, "cost_usd": cost,
                "timestamps": canonical_json(r["timestamps"]),
                "events": canonical_json(r["events"]), "raw": gz(r["raw"])})
            if r["status"] != "ok":
                store.put("session_evidence", evidence_row(run_id, cid, s.id, cond, level,
                                                           repeat, 0, r))
            for v in r["vad"]:
                store.put("vad_events", {
                    "run_id": run_id, "config_id": cid, "sample_id": s.id,
                    "condition": cond, "level": level, "repeat": rep, **v})

        def model_of(j: Job) -> str:
            return "control" if j.unit == CONTROL else units[j.unit][0]["key"]

        def over_cap() -> bool:
            if rc.max_usd and spent > rc.max_usd:
                validity["budget_stop"] = True
                return True
            return False

        def sustain():
            mon.phase = "sustain"

        warm = rc.warmup and rep == 0
        models_v: dict[str, dict] = {}            # parallel: per-model stats
        if parallel:
            n = per_model_level(level)
            per_model_phases(jobs, model_of, n)
            if not warm:
                sustain()
            models_v = await closed_parallel(jobs, one, model_of, warm, over_cap, sustain,
                                             per_model=n)
        else:
            if warm:
                seen, first = set(), []
                for j in jobs:                    # first scheduled session of each unit, once
                    if j.unit not in seen:
                        seen.add(j.unit)
                        first.append(j)
                for j in first:
                    await one(j, "warmup")
            sustain()
        if parallel:
            pass                                  # ran in closed_parallel above
        elif level <= 1:
            for j in jobs:
                if rc.max_usd and spent > rc.max_usd:
                    validity["budget_stop"] = True
                    break
                await one(j, j.phase)
        else:
            t0 = now_ns()
            tasks = []
            for j in jobs:
                delay = t0 + int(j.t_s * 1e9) - now_ns()
                if delay > 0:
                    await asyncio.sleep(delay / 1e9)
                if rc.max_usd and spent > rc.max_usd:
                    validity["budget_stop"] = True
                    break
                if j.unit != CONTROL:
                    mon.phase = j.phase
                tasks.append(asyncio.create_task(one(j, j.phase)))
            await asyncio.gather(*tasks)
        await store.flush()
        written = store.written("results") - before
        v = await mon.stop()
        n_done = sum(completed.values())
        m0 = units[block_units[0]][0]
        name = m0["key"] if len(block_units) == 1 else f"interleaved x{len(block_units)}"
        if parallel:
            name = f"parallel {len({model_of(j) for j in jobs} - {'control'})} models x{len(block_units)}"
        cond = units[block_units[0]][1] if len(block_units) == 1 else "*"
        lang = m0.get("lang", "") if len(block_units) == 1 else ""
        v.update(model=name, condition=cond, level=level, repeat=rep, completed=n_done,
                 **({"lang": lang} if lang else {}),
                 written=written, rows_ok=written == n_done, units=dict(sorted(completed.items())))
        if parallel:
            v["concurrency"] = level_concurrency(rc, sub, level)   # planned, without control
        if models_v:
            v["models"] = models_v
            crashed = {k: x["error"] for k, x in models_v.items() if x.get("error")}
            if crashed:                           # a harness exception, not a vendor failure
                v["crashed"] = crashed
                v["valid"] = False
            for k, x in models_v.items():
                progress(f"    {k:<32} {x['sessions']} sessions in {x['wall_s'] / 60:.1f} min"
                         + (f"  CRASHED: {x['error']}" if x.get("error") else ""))
        validity["levels"].append(v)
        progress(f"  {name:<32} {lang:<3}{cond:<6} level {level:<4g} rep {rep}: "
                 f"{n_done} sessions, loop-lag P99 {v['loop_lag_p99_ms']:.2f} ms, "
                 f"CPU {v['cpu_mean']:.0f}%{'' if v['rows_ok'] else '  ROW MISMATCH'}")

    try:
        blocks = [list(range(len(units)))] if rc.interleave else [[u] for u in range(len(units))]
        if rc.interleave:
            for level in rc.levels:
                for rep in range(rc.repeats):
                    await run_block(blocks[0], level, rep)
        else:                                   # legacy: model, condition, level, repeat
            for b in blocks:
                for level in rc.levels:
                    for rep in range(rc.repeats):
                        await run_block(b, level, rep)
    finally:
        if sampler is not None:
            await asyncio.to_thread(sampler.stop)
        for a in shared.values():
            if hasattr(a, "aclose"):
                await a.aclose()

    validity["valid"] = all(l["valid"] and l["rows_ok"] for l in validity["levels"])
    validity["spent_usd"] = spent
    validity["net_samples"] = 0 if sampler is None else sampler.n
    store.put("runs", {"run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
                       "run_config": canonical_json(rc.model_dump()), "dataset_name": rc.dataset,
                       "dataset_hash": p.dataset_hash, "stop_secs": rc.stop_secs,
                       "instance": canonical_json(instance_info()),
                       "clock": canonical_json(clock_info()),
                       "network": canonical_json(network), "calibration": None,
                       "validity": canonical_json(validity), "status": "done"})
    store.close()
    vad_pool.stop()
    return run_id


def evidence_row(run_id, cid, sid, cond, level, repeat, attempt, r) -> dict:
    """session_evidence row for a failed session (runner and retry share it)."""
    ev = dict(r.get("evidence") or {})
    ts = r.get("timestamps") or {}
    pick = {k: ev.pop(k, None) for k in ("error_text", "http_status", "ws_close_code",
                                         "ws_close_reason", "request_id", "exception_type")}
    return {"run_id": run_id, "config_id": cid, "sample_id": sid, "condition": cond,
            "level": level, "repeat": repeat, "attempt": attempt, "status": r["status"],
            "t_start_ns": ts.get("session_start_ns"), "t_end_ns": ts.get("session_end_ns"),
            **pick, "detail": canonical_json(ev)}


def _mean_session_s(m: dict, samples: list[Sample], cond: str, rc: RunConfig) -> float:
    fs = [s.vad[cond].final_stop_s for s in samples]
    mean_stop = sum(fs) / len(fs)
    if m["mode"] == "batch":
        return mean_stop + 0.5
    return mean_stop + rc.stop_secs + rc.drain_quiet_s + 0.5
