"""Adapter contracts. The runner only talks to these.

Streaming:  open -> send_audio* -> finalize? -> events() ... -> close
Batch:      transcribe(audio up to the final VAD stop)

Timestamps are taken with `clock.now_ns` at the moment bytes are handed to /
received from the socket. Adapters never compute latency; the runner stores raw
timestamps and metrics are computed later.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal, Protocol, runtime_checkable

EventKind = Literal["partial", "final", "finalize_ack", "error", "closed"]


@dataclass
class TranscriptEvent:
    kind: EventKind
    text: str
    recv_ns: int
    from_finalize: bool = False   # vendor says this final answers our finalize
    raw: Any = None


@dataclass
class BatchResult:
    text: str
    request_sent_ns: int
    first_byte_ns: int | None
    done_ns: int
    http_status: int
    usage: dict = field(default_factory=dict)
    raw: Any = None


class AdapterError(Exception):
    def __init__(self, msg: str, http_status: int | None = None, retryable: bool = False):
        super().__init__(msg)
        self.http_status = http_status
        self.retryable = retryable


@runtime_checkable
class StreamingAdapter(Protocol):
    supports_forced_endpoint: bool
    assembly: Literal["append", "cumulative", "replace"]
    async def open(self, sample_rate: int, context: dict) -> None: ...
    async def send_audio(self, chunk: bytes) -> None: ...
    async def finalize(self) -> None: ...
    def events(self) -> AsyncIterator[TranscriptEvent]: ...
    async def close(self) -> None: ...


@runtime_checkable
class BatchAdapter(Protocol):
    async def transcribe(self, audio_pcm: bytes, sample_rate: int, context: dict) -> BatchResult: ...


def api_key(cfg: dict) -> str | None:
    env = cfg.get("api_key_env")
    if not env:
        return None
    val = os.environ.get(env)
    if not val:
        raise AdapterError(f"missing API key: set {env} in .env")
    return val


def assemble(segments: list[str], rule: str) -> str:
    """How a vendor's final segments form the transcript [D17]."""
    segs = [s.strip() for s in segments if s and s.strip()]
    if not segs:
        return ""
    if rule == "append":
        return " ".join(segs)
    return segs[-1]          # cumulative / replace: the last final carries everything


def build(cfg: dict):
    """Instantiate the adapter named in a resolved model config."""
    kind = cfg["adapter"]
    if kind == "mock_stream":
        from .mock import MockStreamAdapter
        return MockStreamAdapter(cfg)
    if kind == "openai_batch":
        from .openai_batch import OpenAIBatchAdapter
        return OpenAIBatchAdapter(cfg)
    if kind == "chat_audio":
        from .chat_audio import ChatAudioAdapter
        return ChatAudioAdapter(cfg)
    if kind == "deepgram_ws":
        from .deepgram_ws import DeepgramAdapter
        return DeepgramAdapter(cfg)
    if kind == "pipecat_service":
        from .pipecat_service import PipecatServiceAdapter
        return PipecatServiceAdapter(cfg)
    if kind == "realtime_ws":
        from .realtime_ws import RealtimeAdapter
        return RealtimeAdapter(cfg)
    raise ValueError(f"unknown adapter {kind!r}")
