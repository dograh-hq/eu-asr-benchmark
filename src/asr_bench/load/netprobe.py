"""Live network sampling during a run: is the network (or a vendor host) degraded *now*?

    NetSampler thread (own event loop, never the timing loop)
        every interval_s: for each target, in parallel
            t0 ──TCP connect──► tcp_ms ──TLS handshake (https/wss)──► tls_ms
        ──► store.put("net_samples", ...)

Targets: each model's host (deduplicated by host:port) and one neutral host that
no vendor controls (default a large CDN). A neutral host that slows down or
fails while a vendor fails points at our network, not the vendor; a vendor host
that fails while the neutral host is fine points at the vendor.

It runs on its own thread and loop so that (a) its TLS handshakes never take time
from the 20 ms pacing loop and (b) its timings are not inflated by harness loop
lag: a slow neutral connect is a network signal, loop lag is SysMon's job.
Timestamps use the same clock as the sessions (`clock.now_ns`, system-wide).
"""
from __future__ import annotations

import asyncio
import ssl
import threading
from urllib.parse import urlparse

from ..clock import now_ns


def target_of(url: str) -> tuple[str, int, bool] | None:
    u = urlparse(url)
    if not u.hostname:
        return None
    tls = u.scheme in ("https", "wss")
    port = u.port or (443 if tls else 80)
    return u.hostname, port, tls


async def probe(host: str, port: int, tls: bool, timeout_s: float) -> dict:
    """One TCP (+TLS) connect. Returns tcp_ms, tls_ms (None without TLS), ok, error."""
    t0 = now_ns()
    w = None
    try:
        r, w = await asyncio.wait_for(asyncio.open_connection(host, port), timeout_s)
        tcp_ms = (now_ns() - t0) / 1e6
        tls_ms = None
        if tls:
            ctx = ssl.create_default_context()
            await asyncio.wait_for(w.start_tls(ctx, server_hostname=host), timeout_s)
            tls_ms = (now_ns() - t0) / 1e6
        return {"tcp_ms": tcp_ms, "tls_ms": tls_ms, "ok": 1, "error": None}
    except Exception as e:
        return {"tcp_ms": None, "tls_ms": None, "ok": 0, "error": f"{type(e).__name__}: {e}"[:300]}
    finally:
        if w is not None:
            try:
                w.close()
            except Exception:
                pass


class NetSampler:
    """`targets`: list of (role, url); role is a model key, 'control' or 'neutral'."""

    def __init__(self, store, run_id: str, targets: list[tuple[str, str]],
                 interval_s: float = 5.0, timeout_s: float = 5.0):
        self.store, self.run_id = store, run_id
        self.interval_s, self.timeout_s = interval_s, timeout_s
        merged: dict[tuple, list[str]] = {}
        for role, url in targets:
            t = target_of(url) if url else None
            if t is not None:
                merged.setdefault(t, [])
                if role not in merged[t]:
                    merged[t].append(role)
        self.targets = [(h, p, tls, ",".join(roles)) for (h, p, tls), roles in merged.items()]
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.n = 0

    def _main(self) -> None:
        from ..pipeline.loop import new_loop
        loop = new_loop()
        try:
            loop.run_until_complete(self._run())
        finally:
            loop.close()

    async def _run(self) -> None:
        while not self._stop.is_set():
            t = now_ns()
            res = await asyncio.gather(*(probe(h, p, tls, self.timeout_s)
                                         for h, p, tls, _ in self.targets))
            for (h, p, tls, roles), r in zip(self.targets, res):
                self.store.put("net_samples", {
                    "run_id": self.run_id, "t_ns": t, "target": f"{h}:{p}", "role": roles,
                    "host": h, "port": p, "tls": int(tls), **r})
                self.n += 1
            nxt = t + int(self.interval_s * 1e9)
            while not self._stop.is_set() and now_ns() < nxt:
                await asyncio.sleep(min(0.05, max(0.0, (nxt - now_ns()) / 1e9)))

    def start(self) -> "NetSampler":
        if self.targets:
            self._thread = threading.Thread(target=self._main, daemon=True, name="asr-bench-net")
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.timeout_s * 2 + 5)
