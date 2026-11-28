"""The one clock every duration in asr-bench is measured on.

`time.monotonic_ns` is GetTickCount64 on Windows with Python 3.12: 15.6 ms
resolution, useless against a 5 ms calibration tolerance. `perf_counter_ns` is
monotonic on every platform (QueryPerformanceCounter on Windows, CLOCK_MONOTONIC
on Linux) with sub-microsecond resolution. Never mix it with wall-clock time.
"""
from __future__ import annotations

import time

now_ns = time.perf_counter_ns


def clock_info() -> dict:
    info = time.get_clock_info("perf_counter")
    return {"name": "perf_counter", "implementation": info.implementation,
            "resolution_s": info.resolution, "monotonic": info.monotonic}
