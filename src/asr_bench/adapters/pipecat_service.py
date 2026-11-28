"""One streaming adapter for any Pipecat `STTService`.

    send_audio ─► svc.queue_frame(InputAudioRawFrame) ─► [svc input task] ─► run_stt ─► vendor
    finalize   ─► svc.queue_frame(VADUserStoppedSpeakingFrame), awaited until processed
    vendor ─► svc receive task ─► svc.push_frame ─► _Tap.queue_frame  ◄── recv_ns taken here
                                                    (downstream: transcripts; upstream: errors)

The service is named in the model config by dotted path and imported when the
adapter is built, so a vendor SDK is only needed when that vendor runs:

    adapter: pipecat_service
    service: pipecat.services.soniox.stt.SonioxSTTService
    api_key_env: SONIOX_API_KEY        # read from the environment, passed as `api_key_arg`
    api_key_arg: api_key               # default api_key; null = do not pass a key
    env_init: {aws_access_key_id: AWS_ACCESS_KEY_ID}   # more env-sourced constructor kwargs
    init: {url: wss://...}             # constructor kwargs; "{sample_id}" etc. filled from context
    params: {model: stt-rt-v6}         # -> svc.Settings(**params); dotted keys nest (a.b: v)
    settings_types: {language_config: pipecat.services.gladia.config.LanguageConfig}
    language_param: language           # where runner.resolve_for_lang writes the language
    forced_endpoint: true              # the service acts on VADUserStoppedSpeakingFrame
    url: wss://...                     # the vendor host, for netcheck only
    close_timeout_s: 2                 # EndFrame wait in close(); Gladia 25 (gladia_stt.py)
    drain_finals_on_close: false       # session closes before fixing the transcript

Pipecat's own VAD frames are the finalize path: every service that can force an
endpoint does it on `VADUserStoppedSpeakingFrame` (Deepgram Finalize, Soniox
finalize, AssemblyAI ForceEndpoint, ElevenLabs manual commit, Speechmatics
EXTERNAL finalize, Gemini audio_stream_end). Services that ignore it (Azure,
Amazon, Google Chirp, Gladia) are configured `forced_endpoint: false` and the
harness measures them on natural endpointing [D18]. `VADUserStartedSpeakingFrame`
is sent once after start: a session is one utterance. The stop frame carries
stop_secs=0 so Pipecat's own STT TTFB timer stays off.

Finals: a `TranscriptionFrame` is `final`. The first one with `finalized=True`
after our finalize is `from_finalize` and is followed by a `finalize_ack`.
Services with explicit confirmation (Deepgram from_finalize, AssemblyAI
turn_is_formatted) set `finalized` only on the confirmed frame; the others mark
every final finalized, so for them the ack is "first final after finalize".

Timestamps: `clock.now_ns` inside `_Tap.queue_frame`, which the service calls
synchronously from its receive task right after parsing the vendor message;
no Pipecat queue sits between the socket read and our timestamp. On the send
side the frame waits one hop in the service's input queue (Pipecat's normal
mode, as in production). `direct_mode: true` processes frames inline instead.

Overhead of the Pipecat hop, measured against the local mock (same session code,
same mock server, 200 ms finalize delay, `from_finalize_ms` minus 200):
    path                     error P50   P95     (12 sessions each, interleaved, mock in
    native mock_stream       +13.7 ms  +16.7 ms  its own process, dev laptop, Windows,
    Pipecat, queued (default)+13.7 ms  +16.5 ms  2026-11-10)
    Pipecat, direct_mode     +12.9 ms  +17.0 ms
The Pipecat hop adds no measurable latency (difference under 1 ms, inside run-to-run
noise). The common ~+14 ms bias is the same for every path: it is the Windows mock's
asyncio.sleep granularity (15.6 ms timer, most likely), not the Pipecat path.
Rerun with `calibrate`-style load on the benchmark server (5 ms P95 gate).

Benchmark-safety deviations from Pipecat defaults, all overridable in `init`:
`reconnect_on_error=False` for websocket services (a silent reconnect would
splice two streams into one result), `audio_passthrough=False` (we do not need
the audio echoed back to us).

Errors: ErrorFrames (and exceptions raised by setup) become `error` events whose
`raw` holds the vendor evidence: error text, exception chain, HTTP status from a
structured attribute (websockets InvalidStatus, aiohttp, httpx...), request-id
response headers, and session/request ids the service object holds (e.g. Gladia
`_session_id`). The same evidence is summarised into the event text, because
the session stores the text, not `raw`. The API key is redacted everywhere.
"""
from __future__ import annotations

import asyncio
import importlib
import os
import re
from typing import Any, AsyncIterator

from ..clock import now_ns
from .base import AdapterError, TranscriptEvent, api_key

_ID_ATTR = re.compile(r"(session|request|connection|conversation|stream|job)_?id$", re.I)
_ID_HEADER = re.compile(r"request[-_]?id|session[-_]?id|trace[-_]?id|correlation", re.I)
_STATUS_TEXT = re.compile(r"\b(?:HTTP|status(?:[ _]code)?)\D{0,3}([1-5]\d\d)\b", re.I)


def _import(path: str):
    mod, _, name = path.rpartition(".")
    try:
        return getattr(importlib.import_module(mod), name)
    except ImportError as e:
        raise ImportError(f"{path}: {e}. Install the vendor extra, e.g. "
                          f"`uv sync --extra vendor-<name>` (see pyproject).") from e


def _fill(v: Any, ctx: dict) -> Any:
    """Put context values into "{key}" placeholders of init kwargs."""
    if isinstance(v, str):
        m = re.fullmatch(r"\{(\w+)\}", v)
        if m and m.group(1) in ctx:
            return ctx[m.group(1)]
        for k, val in ctx.items():
            v = v.replace("{" + k + "}", str(val))
        return v
    if isinstance(v, dict):
        return {k: _fill(x, ctx) for k, x in v.items()}
    if isinstance(v, list):
        return [_fill(x, ctx) for x in v]
    return v


def _nest(params: dict) -> dict:
    out: dict = {}
    for k, v in params.items():
        cur = out
        *head, last = k.split(".")
        for h in head:
            cur = cur.setdefault(h, {})
        if isinstance(v, dict) and isinstance(cur.get(last), dict):
            cur[last].update(v)
        else:
            cur[last] = v
    return out


def _as_language(v: Any) -> Any:
    """Pipecat Language enum where the code is one; raw vendor strings pass through."""
    from pipecat.transcriptions.language import Language
    if isinstance(v, list):
        return [_as_language(x) for x in v]
    if isinstance(v, str):
        try:
            return Language(v)
        except ValueError:
            return v
    return v


def _redact(s: str, secrets: list[str]) -> str:
    for x in secrets:
        if x and len(x) >= 6:
            s = s.replace(x, "***")
    return s


def evidence(error: str, exc: BaseException | None, svc: Any, secrets: list[str]) -> dict:
    """Vendor evidence for an error, JSON-safe and with secrets redacted."""
    ev: dict = {"error": error}
    chain, e, seen = [], exc, set()
    while e is not None and id(e) not in seen and len(chain) < 5:
        seen.add(id(e))
        chain.append(e)
        e = e.__cause__ or e.__context__
    if chain:
        ev["exception"] = [f"{type(x).__name__}: {x}"[:300] for x in chain]
    for x in chain:
        resp = getattr(x, "response", None)
        for obj in (resp, x):
            for attr in ("status_code", "status", "http_status"):
                val = getattr(obj, attr, None) if obj is not None else None
                if isinstance(val, int) and 100 <= val < 600 and "http_status" not in ev:
                    ev["http_status"] = val
        hdrs = getattr(resp, "headers", None)
        if hdrs is not None:
            try:
                ids = {k: str(v) for k, v in dict(hdrs).items() if _ID_HEADER.search(str(k))}
            except Exception:
                ids = {}
            if ids:
                ev.setdefault("response_ids", {}).update(ids)
        body = getattr(resp, "body", None)
        if isinstance(body, (bytes, str)) and body and "response_body" not in ev:
            ev["response_body"] = (body.decode("utf-8", "replace") if isinstance(body, bytes)
                                   else body)[:500]
    if "http_status" not in ev:
        m = _STATUS_TEXT.search(" ".join([error] + ev.get("exception", [])))
        if m:
            ev["http_status_from_text"] = int(m.group(1))
    if svc is not None:
        ids = {}
        for k, v in vars(svc).items():
            if _ID_ATTR.search(k.lstrip("_")) and isinstance(v, (str, int)) and v not in ("", 0):
                ids[k.lstrip("_")] = v
        if ids:
            ev["vendor_ids"] = ids
    return _redact_tree(ev, secrets)


def _redact_tree(v: Any, secrets: list[str]) -> Any:
    if isinstance(v, str):
        return _redact(v, secrets)
    if isinstance(v, dict):
        return {k: _redact_tree(x, secrets) for k, x in v.items()}
    if isinstance(v, list):
        return [_redact_tree(x, secrets) for x in v]
    return v


def summary(ev: dict) -> str:
    """One line for the results table: text, status, ids."""
    parts = [ev.get("error", "")]
    st = ev.get("http_status", ev.get("http_status_from_text"))
    if st is not None:
        parts.append(f"[HTTP {st}]")
    ids = {**ev.get("response_ids", {}), **ev.get("vendor_ids", {})}
    if ids:
        parts.append("[" + " ".join(f"{k}={v}" for k, v in ids.items()) + "]")
    if ev.get("exception") and ev["exception"][0] not in parts[0]:
        parts.append(f"({ev['exception'][0]})")
    return " ".join(p for p in parts if p)[:500]


def close_timeout_s(cfg: dict) -> float:
    """How long close() waits for the service to process EndFrame. Per model:
    `close_timeout_s` in the config (Gladia waits for its server close, ~25 s)."""
    return float(cfg.get("close_timeout_s", 2.0))


def _make_tap():
    from pipecat.frames.frames import ErrorFrame, InterimTranscriptionFrame, TranscriptionFrame
    from pipecat.processors.frame_processor import FrameProcessor

    class _Tap(FrameProcessor):
        """Sits before (upstream end) and after (downstream end) the service.

        `queue_frame` is what the service's push_frame calls, so we timestamp and
        map the frame right there instead of queueing it."""

        def __init__(self, adapter: "PipecatServiceAdapter", **kw):
            super().__init__(**kw)
            self._a = adapter

        async def queue_frame(self, frame, direction=None, callback=None):
            t = now_ns()
            a = self._a
            if isinstance(frame, InterimTranscriptionFrame):
                if frame.text and frame.text.strip():
                    a._q.put_nowait(TranscriptEvent("partial", frame.text.strip(), t))
            elif isinstance(frame, TranscriptionFrame):
                ff = bool(a._finalize_sent and not a._acked and frame.finalized)
                text = (frame.text or "").strip()
                if text:
                    a._q.put_nowait(TranscriptEvent(
                        "final", text, t, from_finalize=ff,
                        raw={"finalized": bool(frame.finalized),
                             "language": str(frame.language) if frame.language else None}))
                if ff:
                    a._acked = True
                    a._q.put_nowait(TranscriptEvent("finalize_ack", "", t))
            elif isinstance(frame, ErrorFrame):
                ev = evidence(str(frame.error), frame.exception, a._svc, a._secrets)
                ev["fatal"] = bool(getattr(frame, "fatal", False))
                cat = getattr(frame, "category", None)
                if cat is not None:
                    ev["category"] = str(getattr(cat, "value", cat))
                a._errors.append(ev)
                a._q.put_nowait(TranscriptEvent("error", summary(ev), t, raw=ev))
    return _Tap


async def _release_azure_off_loop(svc, timeout_s: float = 20.0) -> None:
    """Azure Speech SDK: releasing a SpeechRecognizer whose server has gone silent blocks the
    calling thread until the SDK gives up (11 s measured on the benchmark server, 2026-11-26). Pipecat's
    AzureSTTService does that release on the event loop, which froze every concurrent session
    for ~10 s after each Azure timeout in the 2026-11-24 EU run. Take the recognizer and its
    audio stream away from Pipecat (its _disconnect then finds nothing to do) and stop, release
    and close them in a worker thread instead."""
    rec = getattr(svc, "_speech_recognizer", None)
    if rec is None:
        return
    box = [rec, getattr(svc, "_audio_stream", None)]
    svc._speech_recognizer = None
    svc._audio_stream = None
    del rec

    def _release():
        r, stream = box
        box.clear()
        try:
            r.stop_continuous_recognition_async().get()
        except Exception:
            pass
        del r                                       # last reference: the blocking release runs here
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass

    try:
        await asyncio.wait_for(asyncio.to_thread(_release), timeout_s)
    except Exception:                               # still finishing in the worker; the loop is free
        pass


class PipecatServiceAdapter:
    assembly = "append"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.supports_forced_endpoint = bool(cfg.get("forced_endpoint", False))
        self.assembly = cfg.get("assembly", "append")
        self._cls = _import(cfg["service"])     # loud: a missing SDK is a setup bug
        self._key = api_key(cfg)
        self._env_init = {}
        for kwarg, env in (cfg.get("env_init") or {}).items():
            val = os.environ.get(env)
            if not val:
                raise AdapterError(f"missing credential: set {env} in .env")
            self._env_init[kwarg] = val
        self._secrets = [s for s in [self._key, *self._env_init.values()] if s]
        self._q: asyncio.Queue[TranscriptEvent] = asyncio.Queue()
        self._svc = None
        self._started = False
        self._finalize_sent = False
        self._acked = False
        self._errors: list[dict] = []
        self._closed = False
        self.stop_outcome: dict | None = None

    # ------------------------------------------------------------------ build
    def _settings(self):
        params = dict(self.cfg.get("params") or {})
        if not params:
            return None
        lp = self.cfg.get("language_param", "language")
        if lp in params and "." not in lp:      # nested (vendor models) keep raw strings
            params[lp] = _as_language(params[lp])
        params = _nest(params)
        for k, path in (self.cfg.get("settings_types") or {}).items():
            if isinstance(params.get(k), dict):
                params[k] = _import(path)(**params[k])
        st = getattr(self._cls, "Settings", None)
        if st is None:
            raise ValueError(f"{self.cfg['service']} has no Settings class; params unsupported")
        return st(**params)

    def _kwargs(self, context: dict) -> dict:
        from pipecat.services.websocket_service import WebsocketService
        kw: dict = {"audio_passthrough": False}
        if issubclass(self._cls, WebsocketService):
            kw["reconnect_on_error"] = False
        if self.cfg.get("direct_mode"):
            kw["enable_direct_mode"] = True
        kw.update(_fill(self.cfg.get("init") or {}, context))
        arg = self.cfg.get("api_key_arg", "api_key")
        if self._key and arg:
            kw[arg] = self._key
        kw.update(self._env_init)
        s = self._settings()
        if s is not None:
            kw["settings"] = s
        return kw

    # -------------------------------------------------------------- contract
    async def open(self, sample_rate: int, context: dict) -> None:
        from pipecat.clocks.system_clock import SystemClock
        from pipecat.frames.frames import StartFrame, VADUserStartedSpeakingFrame
        from pipecat.processors.frame_processor import FrameProcessorSetup
        from pipecat.utils.asyncio.task_manager import TaskManager

        self._sr = sample_rate
        self._svc = svc = self._cls(**self._kwargs(context))   # bad kwargs: loud TypeError
        tap = _make_tap()
        self._head, self._tail = tap(self), tap(self)
        self._head.link(svc)
        svc.link(self._tail)
        clock = SystemClock()
        clock.start()
        setup = FrameProcessorSetup(clock=clock, task_manager=TaskManager(loop=asyncio.get_running_loop()),
                                    pipeline_worker=None, audio_in_sample_rate=sample_rate)
        try:
            await svc.setup(setup)           # most services connect here
            await self._queue(StartFrame(audio_in_sample_rate=sample_rate), wait=True)
            self._started = True
        except AdapterError:
            raise
        except Exception as e:
            ev = evidence(f"{type(e).__name__}: {e}", e, svc, self._secrets)
            raise self._open_error(ev) from e
        if self._errors:                       # the service reported instead of raising
            raise self._open_error(self._errors[0])
        await self._queue(VADUserStartedSpeakingFrame(start_secs=0.0), wait=False)

    def _open_error(self, ev: dict) -> AdapterError:
        st = ev.get("http_status", ev.get("http_status_from_text"))
        err = AdapterError(summary(ev), http_status=st,
                           retryable=st in (408, 429) or (st is not None and st >= 500))
        err.evidence = ev
        return err

    async def _queue(self, frame, wait: bool, timeout: float = 5.0) -> None:
        if not wait:
            await self._svc.queue_frame(frame)
            return
        done = asyncio.Event()

        async def cb(*_):
            done.set()
        await self._svc.queue_frame(frame, callback=cb)
        await asyncio.wait_for(done.wait(), timeout)

    async def send_audio(self, chunk: bytes) -> None:
        from pipecat.frames.frames import InputAudioRawFrame
        await self._svc.queue_frame(InputAudioRawFrame(audio=chunk, sample_rate=self._sr,
                                                       num_channels=1))

    async def finalize(self) -> None:
        from pipecat.frames.frames import VADUserStoppedSpeakingFrame
        self._finalize_sent = True
        # Returns once the service has handed its finalize message to the vendor.
        await self._queue(VADUserStoppedSpeakingFrame(stop_secs=0.0), wait=True,
                          timeout=float(self.cfg.get("finalize_timeout_s", 2.0)))

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            ev = await self._q.get()
            yield ev
            if ev.kind == "closed":
                return

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        from pipecat.frames.frames import CancelFrame, EndFrame
        svc = self._svc
        if svc is not None:
            await _release_azure_off_loop(svc)
            try:
                if self._started:
                    try:
                        await self._queue(EndFrame(), wait=True,
                                          timeout=close_timeout_s(self.cfg))
                    except Exception:
                        await self._queue(CancelFrame(), wait=True, timeout=1.0)
            except Exception:
                pass
            try:
                await asyncio.wait_for(svc.cleanup(), 2.0)
            except Exception:
                pass
            self._check_stop_outcome(svc)
        self._q.put_nowait(TranscriptEvent("closed", "", now_ns()))

    def _check_stop_outcome(self, svc) -> None:
        """Services that wait for the vendor to close (gladia_stt.DrainingGladiaSTTService)
        expose `stop_outcome`. Anything but a clean server close becomes an error event
        with `error_class`, so a possibly truncated transcript is never stored as ok."""
        if not self._started or not hasattr(svc, "stop_outcome"):
            return
        so = svc.stop_outcome
        if so is None:      # EndFrame never got through stop(): close_timeout_s too short
            so = {"result": "timeout", "detail": "stop() did not finish within close_timeout_s"}
        self.stop_outcome = so
        res = so.get("result")
        if res in ("server_closed", "no_socket"):
            return
        if res == "timeout":
            cls, msg = "vendor_stall", "vendor did not close the session after stop"
        else:
            cls, msg = "vendor_close", f"vendor session did not close cleanly ({res})"
        ev = evidence(msg, None, svc, self._secrets)
        ev.update(error_class=cls, stop=_redact_tree(so, self._secrets))
        self._errors.append(ev)
        self._q.put_nowait(TranscriptEvent("error", summary(ev), now_ns(), raw=ev))

    def session_meta(self) -> dict:
        """Vendor ids the service holds (e.g. Gladia `_session_id`) and how it stopped;
        stored in the result's `raw` for every session, not only failures."""
        meta: dict = {}
        if self._svc is not None:
            ids = evidence("", None, self._svc, self._secrets).get("vendor_ids")
            if ids:
                meta["vendor_ids"] = ids
        so = getattr(self, "stop_outcome", None)
        if so is not None:
            meta["stop"] = _redact_tree(so, self._secrets)
        return meta
