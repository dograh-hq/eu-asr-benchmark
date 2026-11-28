"""One utterance through one model: real-time playback, live VAD, raw timestamps.

    playback (paced 20 ms, drift-corrected from stream start)
        │ chunk i ──► adapter.send_audio        (streaming)
        └─────────► LiveVad (own thread) ──► final stop? ──► finalize()  (streaming, forced)
                                                        └──► transcribe(audio[:stop])  (batch)
    collector: adapter.events() ──► [kind, text, recv_ns, from_finalize]

Anchor [D6, D20]: speech_end_ns = stream_start_ns + final_stop_offset - stop_secs.
"Final stop" is the live stop event at the offset labelled at import [D12].
Nothing here computes latency; `metrics.latency` does that from what we store.

Evidence: every result carries `evidence` (exception type, error text, HTTP status,
websocket close code/reason, vendor request id when the adapter exposes one in an
event's `raw` or in an exception's response headers) and `timestamps` carries
session_start_ns / session_end_ns, so failure attribution can place every
session, including connect errors, on the run's timeline.

Close (2026-11-24): `ad.close()` is bounded by `close_wait_s(cfg)`, derived from the
model's `close_timeout_s` (unset -> the old fixed 5 s). A model with
`drain_finals_on_close: true` (Gladia) is closed BEFORE the outcome is computed,
with the collector still running, so finals the vendor sends after its stop message
count for the transcript and for latency exactly like any other final (each with its
own recv_ns; the close wait itself adds nothing to the metric). An adapter error
raised during that close with an `error_class` fails the session (vendor_stall: the
vendor never closed the session, so the transcript may be truncated); other errors
during close are kept as evidence only.

Connect quota: a connect refused with HTTP 429 (any vendor; Gladia's "Maximum number
of concurrent sessions reached") is retried after `connect_backoff_s` (default 15,
30, 60, 60, 60, 60 s, ~4.75 min in all) with a fresh adapter, instead of failing at
once, so a full quota slows a vendor's queue down instead of burning through it.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

from ..adapters.base import AdapterError, assemble, build
from ..clock import now_ns
from .loop import sleep_until_ns
from .vad import LiveVad


@dataclass
class SessionSpec:
    sample_id: str
    condition: str
    pcm: bytes
    sample_rate: int
    final_stop_s: float
    reference: str
    stop_secs: float = 0.2
    chunk_ms: int = 20
    drain_quiet_s: float = 2.0        # "last segment" = last before this much quiet (Pipecat)
    max_drain_s: float = 10.0         # hard cap after speech end (Pipecat max_silence_timeout)
    extra_context: dict = field(default_factory=dict)


CONNECT_BACKOFF_S = (15.0, 30.0, 60.0, 60.0, 60.0, 60.0)
_QUOTA_TEXT = re.compile(r"maximum number of concurrent sessions|too many requests|"
                         r"(?<![\w.])429(?![\w.])", re.I)


def close_wait_s(cfg: dict) -> float:
    """Outer bound on adapter.close(): 5 s when the model sets no `close_timeout_s`
    (the old fixed value), else that plus the adapter's 2 s cleanup and 1 s slack."""
    ct = cfg.get("close_timeout_s")
    return 5.0 if ct is None else max(5.0, float(ct) + 3.0)


def is_quota_error(e: BaseException) -> bool:
    """A connect refused for quota/rate: HTTP 429 in the evidence or the error text."""
    extra = getattr(e, "evidence", None) or {}
    if 429 in (exc_evidence(e).get("http_status"), extra.get("http_status"),
               extra.get("http_status_from_text")):
        return True
    texts, x, n = [], e, 0
    while x is not None and n < 3:
        texts.append(str(x))
        x, n = x.__cause__ or x.__context__, n + 1
    return bool(_QUOTA_TEXT.search(" ".join(texts)))


async def _open_with_backoff(cfg: dict, spec: "SessionSpec", ctx: dict, box: list,
                             owned: bool, tmo: dict, ts: dict, ev_out: dict) -> None:
    """Open box[0]; on a 429 at connect, wait and retry with a fresh adapter in box[0]
    (box[1]: start of the current attempt). Raises the last error when the schedule
    is used up. Only an adapter this session built is rebuilt (a caller's shared
    adapter is opened once, as before)."""
    backoff = list(cfg.get("connect_backoff_s", CONNECT_BACKOFF_S)) if owned else []
    waits: list[dict] = []
    try:
        while True:
            box[1] = now_ns()
            try:
                await asyncio.wait_for(box[0].open(spec.sample_rate, ctx), tmo["connect_s"])
                return
            except Exception as e:
                if not (backoff and is_quota_error(e)):
                    raise
                w = float(backoff.pop(0))
                waits.append({"wait_s": w, "error": f"{type(e).__name__}: {e}"[:300]})
                try:
                    await asyncio.wait_for(box[0].close(), close_wait_s(cfg))
                except Exception:
                    pass
                await asyncio.sleep(w)
                box[0] = build(cfg)
    finally:
        if waits:
            ts["connect_attempts"] = len(waits) + 1
            ts["connect_backoff_s"] = sum(x["wait_s"] for x in waits)
            ev_out["connect_backoff"] = waits


def _timeouts(cfg: dict) -> dict:
    t = {"connect_s": 10.0, "final_after_speech_end_s": 5.0, "batch_request_s": 30.0}
    t.update(cfg.get("timeouts") or {})
    return t


async def run_session(cfg: dict, spec: SessionSpec, adapter=None) -> dict:
    """Returns a result dict ready for the `results` table (minus run keys)."""
    mode = cfg["mode"]
    tmo = _timeouts(cfg)
    out = {"status": "ok", "error": None, "http_status": None, "text": "", "raw": None}
    ev_out: dict = {}
    out["evidence"] = ev_out
    ts: dict = {"stop_secs": spec.stop_secs, "chunk_ms": spec.chunk_ms,
                "final_stop_offset_s": spec.final_stop_s, "session_start_ns": now_ns()}
    events: list[list] = []
    vad = LiveVad(spec.sample_rate, spec.stop_secs)
    ctx = {"sample_id": spec.sample_id, "mock_text": spec.reference,
           "speech_end_s": spec.final_stop_s - spec.stop_secs, **spec.extra_context}
    ad = adapter or build(cfg)
    closing = False           # set once the drain-on-close teardown has begun
    final_stop = asyncio.Event()
    batch_task: asyncio.Task | None = None
    tasks: list[asyncio.Task] = []
    chunk_bytes = int(spec.sample_rate * spec.chunk_ms / 1000) * 2
    chunk_ns = spec.chunk_ms * 1_000_000
    slips: list[int] = []

    try:
        # ---------------------------------------------------------------- open
        if mode == "streaming":
            box = [ad, now_ns()]
            try:
                await _open_with_backoff(cfg, spec, ctx, box, adapter is None, tmo, ts, ev_out)
            except Exception as e:
                # websockets' InvalidStatus/InvalidHandshake are not OSErrors; any failure to
                # open is a connect error, with the exception kept as evidence.
                ad = box[0]
                out.update(status="connect_error", error=f"{type(e).__name__}: {e}")
                ev_out.update(exc_evidence(e))
                if is_quota_error(e):
                    out["http_status"] = 429
                meta = ad.session_meta() if hasattr(ad, "session_meta") else {}
                if meta:
                    out["raw"] = meta
                return _finish(out, ts, events, vad, slips)
            ad = box[0]
            # connect_ms times the successful attempt only (any 429 back-off is in
            # timestamps.connect_backoff_s)
            ts["open_ns"], ts["connect_ms"] = now_ns(), (now_ns() - box[1]) / 1e6

            async def collect():
                async for ev in ad.events():
                    if closing and ev.kind == "closed":
                        continue
                    events.append([ev.kind, ev.text, ev.recv_ns, ev.from_finalize])
                    _note_event(ev_out, ev)
                    if ev.kind != "error" or out["status"] != "ok":
                        continue
                    cls = ev.raw.get("error_class") if isinstance(ev.raw, dict) else None
                    if not closing:
                        out.update(status="vendor_error", error=ev.text)
                    elif cls == "vendor_stall":
                        out.update(status="vendor_stall", error=ev.text)
                    elif cls:
                        out.update(status="vendor_error", error=ev.text)
                    else:      # e.g. a socket-close hiccup after a complete transcript
                        ev_out.setdefault("close_errors", []).append(ev.text[:300])
            tasks.append(asyncio.create_task(collect()))

        # ------------------------------------------------------- VAD consumer

        async def on_final_stop():
            ts["final_stop_detect_ns"] = now_ns()
            if mode == "streaming" and ad.supports_forced_endpoint:
                ts["finalize_sent_ns"] = now_ns()
                await ad.finalize()
                ts["finalize_done_ns"] = now_ns()
            elif mode == "batch":
                nonlocal batch_task
                n = int(round(spec.final_stop_s * spec.sample_rate)) * 2
                batch_task = asyncio.create_task(asyncio.wait_for(
                    ad.transcribe(spec.pcm[:n], spec.sample_rate, ctx), tmo["batch_request_s"]))
            final_stop.set()

        async def vad_consumer():
            async for ev in vad.stream():
                if (ev.kind == "stop" and not final_stop.is_set()
                        and abs(ev.audio_offset_s - spec.final_stop_s) < 1e-6):
                    await on_final_stop()
        tasks.append(asyncio.create_task(vad_consumer()))

        # ------------------------------------------------------------ playback
        start = now_ns()
        ts["stream_start_ns"] = start
        ts["speech_end_ns"] = start + int((spec.final_stop_s - spec.stop_secs) * 1e9)
        n_chunks = (len(spec.pcm) + chunk_bytes - 1) // chunk_bytes
        silence = bytes(chunk_bytes)
        i = 0
        hard_end = ts["speech_end_ns"] + int(spec.max_drain_s * 1e9)
        while True:
            target = start + (i + 1) * chunk_ns   # a mic delivers a chunk when it ends
            await sleep_until_ns(target, now_ns)
            sent = now_ns()
            slips.append(sent - target)
            chunk = spec.pcm[i * chunk_bytes:(i + 1) * chunk_bytes] if i < n_chunks else silence
            if mode == "streaming":
                try:
                    await ad.send_audio(chunk)
                except Exception as e:
                    out.update(status="disconnected", error=f"{type(e).__name__}: {e}")
                    ev_out.update(exc_evidence(e))
                    break
            if i < n_chunks:
                vad.push(chunk)
            i += 1
            if i == n_chunks:
                ts["last_audio_sent_ns"] = now_ns()
            if mode == "batch":
                if final_stop.is_set() or i >= n_chunks:
                    break
                continue
            # streaming: keep silence flowing until the vendor has gone quiet
            if i >= n_chunks and _stream_done(events, ts, spec, now_ns(), tmo, final_stop):
                break
            if now_ns() > hard_end:
                break
        vad.end()
        await tasks[-1]   # VAD consumer drained

        if mode == "streaming" and cfg.get("drain_finals_on_close"):
            # Close with the collector alive: trailing finals and a stall error land in
            # `events` / `out` before the outcome below is fixed.
            closing = True
            ts["close_start_ns"] = now_ns()
            try:
                await asyncio.wait_for(ad.close(), close_wait_s(cfg))
            except Exception as e:
                ev_out["close_exception"] = f"{type(e).__name__}: {e}"[:300]
            ts["close_end_ns"] = now_ns()
            try:      # the collector ends on the adapter's "closed" event
                await asyncio.wait_for(asyncio.shield(tasks[0]), 1.0)
            except Exception:
                pass

        # ------------------------------------------------------------- outcome
        if mode == "batch":
            if batch_task is None:
                out.update(status="no_final_stop", error="live VAD never hit the labelled stop")
            else:
                try:
                    r = await batch_task
                    ts.update(request_sent_ns=r.request_sent_ns, first_byte_ns=r.first_byte_ns,
                              done_ns=r.done_ns)
                    out.update(text=r.text, http_status=r.http_status,
                               raw={"usage": r.usage, "body": r.raw})
                except asyncio.TimeoutError as e:
                    out.update(status="timeout", error="batch request timeout")
                    ev_out.update(exc_evidence(e))
                except AdapterError as e:
                    out.update(status="timeout" if "timeout" in str(e) else "vendor_error",
                               error=str(e), http_status=e.http_status)
                    ev_out.update(exc_evidence(e))
        else:
            if not final_stop.is_set():
                out.update(status="no_final_stop", error="live VAD never hit the labelled stop")
            finals = [e for e in events if e[0] == "final"]
            deadline = ts["speech_end_ns"] + int(tmo["final_after_speech_end_s"] * 1e9)
            if out["status"] == "ok" and not any(e[2] <= deadline for e in finals):
                out.update(status="timeout", error="no final within timeout of speech end")
            out["text"] = assemble([e[1] for e in finals], getattr(ad, "assembly", "append"))
            meta = ad.session_meta() if hasattr(ad, "session_meta") else {}
            if "close_start_ns" in ts:
                meta["trailing_finals"] = sum(1 for e in finals if e[2] >= ts["close_start_ns"])
            if meta:
                out["raw"] = meta
            if out["status"] != "ok":
                _stream_evidence(ev_out, ad, events, ts)
        return _finish(out, ts, events, vad, slips)
    finally:
        for t in tasks:
            t.cancel()
        if mode == "streaming":
            try:
                await asyncio.wait_for(ad.close(), close_wait_s(cfg))
            except Exception:
                pass
        vad.close()


def _stream_done(events, ts, spec, now, tmo, final_stop) -> bool:
    if not final_stop.is_set():
        return False
    finals = [e for e in events if e[0] == "final"]
    quiet_ns = int(spec.drain_quiet_s * 1e9)
    if not finals:
        return now > ts["speech_end_ns"] + int(tmo["final_after_speech_end_s"] * 1e9)
    last = max(e[2] for e in finals)
    anchor = max(last, ts.get("final_stop_detect_ns", 0))
    return now - anchor >= quiet_ns


# ------------------------------------------------------------------ evidence
_RID_KEYS = ("request_id", "requestid", "request-id", "x-request-id", "dg-request-id",
             "x-amzn-requestid", "trace_id", "trace-id")


def find_request_id(obj, depth: int = 0) -> str | None:
    """A vendor request id anywhere in a raw message (dict/list), 4 levels deep."""
    if depth > 4 or obj is None:
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in _RID_KEYS and isinstance(v, (str, int)) and v:
                return str(v)[:200]
        for v in obj.values():
            r = find_request_id(v, depth + 1)
            if r:
                return r
    elif isinstance(obj, (list, tuple)):
        for v in obj[:20]:
            r = find_request_id(v, depth + 1)
            if r:
                return r
    return None


def _headers_request_id(headers) -> str | None:
    if headers is None:
        return None
    try:
        items = list(headers.items())
    except Exception:
        return None
    for k, v in items:
        if str(k).lower() in _RID_KEYS and v:
            return str(v)[:200]
    return None


def exc_evidence(e: BaseException) -> dict:
    """Evidence from an exception and its cause: HTTP status, close code, request id."""
    ev: dict = {"exception_type": type(e).__name__, "error_text": str(e)[:500]}
    seen = 0
    x: BaseException | None = e
    while x is not None and seen < 3:
        seen += 1
        hs = getattr(x, "http_status", None)
        if isinstance(hs, int):
            ev.setdefault("http_status", hs)
        resp = getattr(x, "response", None)
        if resp is not None:
            sc = getattr(resp, "status_code", None) or getattr(resp, "status", None)
            if isinstance(sc, int):
                ev.setdefault("http_status", sc)
            rid = _headers_request_id(getattr(resp, "headers", None))
            if rid:
                ev.setdefault("request_id", rid)
        rcvd = getattr(x, "rcvd", None)            # websockets ConnectionClosed
        if rcvd is not None and getattr(rcvd, "code", None) is not None:
            ev.setdefault("ws_close_code", int(rcvd.code))
            ev.setdefault("ws_close_reason", str(getattr(rcvd, "reason", "") or "")[:200])
        x = x.__cause__ or x.__context__
    return ev


def _note_event(ev_out: dict, ev) -> None:
    """Keep vendor error/close messages and the first request id a vendor sends."""
    if "request_id" not in ev_out and ev.raw is not None:
        rid = find_request_id(ev.raw)
        if rid:
            ev_out["request_id"] = rid
    if ev.kind in ("error", "closed"):
        lst = ev_out.setdefault("vendor_events", [])
        if len(lst) < 5:
            raw = ev.raw if isinstance(ev.raw, (dict, list, str, int, float)) else None
            lst.append({"kind": ev.kind, "text": (ev.text or "")[:300], "raw": raw})
        if isinstance(ev.raw, dict):
            for k in ("code", "status", "status_code"):
                v = ev.raw.get(k)
                if isinstance(v, int) and 100 <= v < 600:
                    ev_out.setdefault("http_status", v)
                    break


def _stream_evidence(ev_out: dict, ad, events: list, ts: dict) -> None:
    ws = getattr(ad, "_ws", None)
    code = getattr(ws, "close_code", None)
    if isinstance(code, int):
        ev_out.setdefault("ws_close_code", code)
        ev_out.setdefault("ws_close_reason", str(getattr(ws, "close_reason", "") or "")[:200])
    kinds = [e[0] for e in events]
    ev_out["n_partials"] = kinds.count("partial")
    ev_out["n_finals"] = kinds.count("final")
    ev_out["finalize_ack"] = "finalize_ack" in kinds
    if events:
        ev_out["last_event_kind"] = events[-1][0]
        if "speech_end_ns" in ts:
            ev_out["last_event_after_speech_end_ms"] = (events[-1][2] - ts["speech_end_ns"]) / 1e6


def _finish(out, ts, events, vad, slips) -> dict:
    ts["session_end_ns"] = now_ns()
    ev = out.setdefault("evidence", {})
    if out["status"] != "ok":
        ev.setdefault("error_text", (out["error"] or "")[:500])
        if out["http_status"] is not None:
            ev.setdefault("http_status", out["http_status"])
    s = sorted(slips)
    if s:
        ts["slip_p50_ms"] = s[len(s) // 2] / 1e6
        ts["slip_p99_ms"] = s[min(len(s) - 1, int(len(s) * 0.99))] / 1e6
        ts["slip_max_ms"] = s[-1] / 1e6
    out["timestamps"] = ts
    out["events"] = events
    out["vad"] = [vars(e) for e in vad.events]
    return out
