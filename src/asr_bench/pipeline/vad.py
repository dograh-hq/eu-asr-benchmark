"""Silero VAD with exact audio offsets, using Pipecat's own analyzer for parity.

Pipecat's `VADAnalyzer._run_analyzer` evaluates state transitions once per call,
after consuming every full window in the buffer. Feeding it exactly one window
per call makes each transition land on a known window, so the event's audio
offset is exact: `(windows consumed) * window / sr`. That offset is the latency
anchor [D20]; the wall-clock callback time is recorded only as a diagnostic.

Threads, not processes: like Pipecat, each stream gets its own analyzer and a
single worker thread (ONNX Runtime releases the GIL). One state per stream,
frames strictly in order.
"""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ..clock import now_ns

DEFAULT_STOP_SECS = 0.2


@dataclass
class VadEvent:
    kind: str                 # "start" | "stop"
    audio_offset_s: float     # offset of the end of the window that triggered it
    enqueue_ns: int = 0
    start_ns: int = 0
    finish_ns: int = 0
    callback_ns: int = 0


def _make_analyzer(sample_rate: int, stop_secs: float):
    import asr_bench  # noqa: F401  (quiets loguru before pipecat imports)
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADParams
    a = SileroVADAnalyzer(sample_rate=sample_rate, params=VADParams(stop_secs=stop_secs))
    a.set_sample_rate(sample_rate)
    return a


class OffsetVad:
    """Synchronous core: feed PCM16 bytes in any chunking, get exact events."""

    def __init__(self, sample_rate: int, stop_secs: float = DEFAULT_STOP_SECS):
        from pipecat.audio.vad.vad_analyzer import VADState
        self._Speaking, self._Quiet = VADState.SPEAKING, VADState.QUIET
        self.sample_rate = sample_rate
        self.stop_secs = stop_secs
        self._a = _make_analyzer(sample_rate, stop_secs)
        self._win_bytes = self._a.num_frames_required() * 2
        self._buf = b""
        self._windows = 0
        self._speaking = False

    def reset(self) -> None:
        """Back to a fresh stream: model state, counters, buffers, volume history."""
        from pipecat.audio.volume import AudioVolumeTracker
        a = self._a
        a._model.reset_states()
        a._windows_since_reset = 0
        a._low_confidence_windows = 0
        a._vad_buffer = b""
        a._volume_tracker = AudioVolumeTracker()
        a._prev_volume = 0.0
        a.set_sample_rate(self.sample_rate)     # also resets start/stop counters and state
        self._buf, self._windows, self._speaking = b"", 0, False

    @property
    def window_s(self) -> float:
        return self._win_bytes / 2 / self.sample_rate

    def feed(self, pcm: bytes) -> list[VadEvent]:
        self._buf += pcm
        events = []
        while len(self._buf) >= self._win_bytes:
            win, self._buf = self._buf[: self._win_bytes], self._buf[self._win_bytes:]
            state = self._a._run_analyzer(win)
            self._windows += 1
            offset = self._windows * self.window_s
            if state == self._Speaking and not self._speaking:
                self._speaking = True
                events.append(VadEvent("start", offset))
            elif state == self._Quiet and self._speaking:
                self._speaking = False
                events.append(VadEvent("stop", offset))
        return events


# ---------------------------------------------------------------- analyzer pool
# Loading Silero takes 150-300 ms. Doing that per session on the event loop
# stalls every other stream, so analyzers are pooled, reset between streams,
# and created (on a miss) inside the VAD worker thread, never on the loop.
_POOL: dict[tuple[int, float], list[OffsetVad]] = {}
_POOL_LOCK = threading.Lock()


def acquire(sample_rate: int, stop_secs: float) -> OffsetVad:
    with _POOL_LOCK:
        free = _POOL.get((sample_rate, stop_secs))
        if free:
            return free.pop()
    return OffsetVad(sample_rate, stop_secs)


def release(v: OffsetVad) -> None:
    v.reset()
    with _POOL_LOCK:
        _POOL.setdefault((v.sample_rate, v.stop_secs), []).append(v)


def prewarm(sample_rate: int, stop_secs: float, n: int) -> None:
    """Fill the pool before timing starts."""
    with _POOL_LOCK:
        have = len(_POOL.get((sample_rate, stop_secs), []))
    for _ in range(max(0, n - have)):
        release(OffsetVad(sample_rate, stop_secs))


def label(pcm: bytes, sample_rate: int, stop_secs: float = DEFAULT_STOP_SECS) -> dict:
    """Offline labelling at import [D12]: segments and the final stop offset."""
    vad = acquire(sample_rate, stop_secs)
    segments, start = [], None
    for ev in vad.feed(pcm):
        if ev.kind == "start":
            start = ev.audio_offset_s
        elif start is not None:
            segments.append((round(start, 4), round(ev.audio_offset_s, 4)))
            start = None
    final = segments[-1][1] if segments and start is None else None
    window_s = vad.window_s
    release(vad)
    return {"stop_secs": stop_secs, "segments": segments, "final_stop_s": final,
            "window_s": window_s}



# ------------------------------------------------------------------ live VAD
class LiveVad:
    """Per-stream live VAD for the run loop [D7].

    push(chunk) never blocks; events() yields VadEvents then ends after end().
    Backend: the process pool in `vad_pool` when started (all timed runs), else
    one worker thread (unit tests, tools). Threads share the GIL with the timing
    loop and stall it at ~8+ streams, which calibrate showed; never time with them.
    """

    def __init__(self, sample_rate: int, stop_secs: float = DEFAULT_STOP_SECS):
        from . import vad_pool
        self.sample_rate, self.stop_secs = sample_rate, stop_secs
        self.events: list[VadEvent] = []
        self._q: asyncio.Queue = asyncio.Queue()
        self._loop = asyncio.get_running_loop()
        self._pool = vad_pool.current()
        if self._pool is not None:
            self._sid = self._pool.open(sample_rate, stop_secs, self._deliver)
        else:
            self._core: OffsetVad | None = None
            self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vad")

    # called from a reader/worker thread
    def _deliver(self, item) -> None:
        self._loop.call_soon_threadsafe(self._q.put_nowait, item)

    def _thread_feed(self, pcm: bytes, enqueue_ns: int) -> None:
        if self._core is None:
            self._core = acquire(self.sample_rate, self.stop_secs)
        start = now_ns()
        evs = self._core.feed(pcm)
        fin = now_ns()
        for e in evs:
            e.enqueue_ns, e.start_ns, e.finish_ns = enqueue_ns, start, fin
            self._deliver(e)

    def push(self, pcm: bytes) -> None:
        if self._pool is not None:
            self._pool.feed(self._sid, pcm, now_ns())
        else:
            self._ex.submit(self._thread_feed, pcm, now_ns())

    def end(self) -> None:
        """No more audio; events() finishes once everything pushed is processed."""
        if self._pool is not None:
            self._pool.end(self._sid)
        else:
            self._ex.submit(self._deliver, None)

    async def stream(self):
        while True:
            ev = await self._q.get()
            if ev is None:
                return
            ev.callback_ns = now_ns()
            self.events.append(ev)
            yield ev

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close(self._sid)
            return

        def give_back():
            core, self._core = self._core, None
            if core is not None:
                release(core)
        try:
            self._ex.submit(give_back)
        except RuntimeError:
            pass
        self._ex.shutdown(wait=False)
