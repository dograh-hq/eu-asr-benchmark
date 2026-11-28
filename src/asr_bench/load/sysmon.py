"""Protect the measurement: event-loop lag and machine load, recorded per second.

A 10 ms ticker measures how late the loop wakes it. If the loop is late, every
timestamp taken on it is late too, so a run whose loop-lag P99 exceeds 5 ms is
marked invalid. CPU above 80 % sustained is flagged.
"""
from __future__ import annotations

import asyncio

import psutil

from ..clock import now_ns
from ..metrics.latency import percentile


class SysMon:
    def __init__(self, store, run_id: str, tick_ms: float = 10.0):
        self.store, self.run_id, self.tick_ns = store, run_id, int(tick_ms * 1e6)
        self.lags_ms: list[float] = []
        self.cpu: list[float] = []
        self.level: float = 0
        self.phase: str = ""
        self.active = 0
        self._task: asyncio.Task | None = None
        self._probe: asyncio.Task | None = None
        self._proc = psutil.Process()

    async def _run(self):
        psutil.cpu_percent(None)
        net0 = psutil.net_io_counters()
        sec_lags: list[float] = []
        next_t = now_ns() + self.tick_ns
        last_sample = now_ns()
        while True:
            await asyncio.sleep(max(0.0, (next_t - now_ns()) / 1e9))
            lag = (now_ns() - next_t) / 1e6
            sec_lags.append(lag)
            self.lags_ms.append(lag)
            next_t += self.tick_ns
            if now_ns() < next_t - self.tick_ns:   # never let the schedule run ahead
                next_t = now_ns() + self.tick_ns
            if now_ns() - last_sample >= 1_000_000_000 and (self._probe is None or self._probe.done()):
                last_sample = now_ns()
                self._probe = asyncio.create_task(self._sample(last_sample, sec_lags, net0))
                sec_lags = []

    async def _sample(self, t_ns: int, sec_lags: list, net0) -> None:
        """psutil calls can take 100+ ms on Windows: never on the event loop."""
        def probe():
            cpu = psutil.cpu_percent(None)
            net = psutil.net_io_counters()
            try:
                socks = len(self._proc.net_connections())
            except Exception:
                socks = -1
            return cpu, net, socks, self._proc.memory_info().rss / 2**20
        cpu, net, socks, mem = await asyncio.to_thread(probe)
        self.cpu.append(cpu)
        self.store.put("system_metrics", {
            "run_id": self.run_id, "t_ns": t_ns, "level": self.level, "phase": self.phase,
            "cpu_pct": cpu, "mem_mb": mem, "sockets": socks,
            "loop_lag_max_ms": max(sec_lags, default=0.0), "active_streams": self.active,
            "net_sent": net.bytes_sent - net0.bytes_sent,
            "net_recv": net.bytes_recv - net0.bytes_recv})

    def start(self):
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> dict:
        if self._task:
            self._task.cancel()
        if self._probe:
            self._probe.cancel()
        p99 = percentile(self.lags_ms, 99) or 0.0
        hot = sum(1 for c in self.cpu if c > 80) / max(1, len(self.cpu))
        return {"loop_lag_p99_ms": p99, "loop_lag_max_ms": max(self.lags_ms, default=0.0),
                "cpu_mean": sum(self.cpu) / max(1, len(self.cpu)),
                "cpu_over_80_frac": hot,
                "valid": p99 <= 5.0, "cpu_flag": hot > 0.5}
