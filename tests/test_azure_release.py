"""Azure recognizer release must not block the event loop (the 2026-11-24 ~10 s freezes)."""
import asyncio
import time

from asr_bench.adapters.pipecat_service import _release_azure_off_loop


class _Future:
    def get(self):
        return None


class _BlockingRecognizer:
    """Stands in for azure SpeechRecognizer: releasing it blocks the releasing thread."""
    released_on = None

    def stop_continuous_recognition_async(self):
        return _Future()

    def __del__(self):
        import threading
        _BlockingRecognizer.released_on = threading.current_thread().name
        time.sleep(0.6)


class _Stream:
    closed = False

    def close(self):
        self.closed = True


class _Svc:
    def __init__(self):
        self._speech_recognizer = _BlockingRecognizer()
        self._audio_stream = _Stream()


def test_release_runs_off_the_event_loop():
    svc = _Svc()
    stream = svc._audio_stream
    lag = []

    async def ticker():
        last = time.perf_counter()
        for _ in range(60):
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            lag.append(now - last - 0.01)
            last = now

    async def main():
        t = asyncio.create_task(ticker())
        await _release_azure_off_loop(svc)
        await t

    asyncio.run(main())
    assert svc._speech_recognizer is None and svc._audio_stream is None   # Pipecat's _disconnect: no-op
    assert stream.closed
    assert _BlockingRecognizer.released_on != "MainThread"
    assert max(lag) < 0.3                                                   # loop kept ticking


def test_services_without_a_recognizer_are_untouched():
    class Other:
        _audio_stream = "x"
    o = Other()
    asyncio.run(_release_azure_off_loop(o))
    assert o._audio_stream == "x"
