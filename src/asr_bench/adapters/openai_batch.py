"""Batch adapters over HTTP: OpenAI-compatible transcriptions and chat-with-audio.

One shared httpx.AsyncClient per adapter instance (connection reuse matters
under load). Timeouts come from the model config [D11].
"""
from __future__ import annotations

import base64

import httpx

from ..clock import now_ns
from ..datasets.audio import resample, from_pcm16, to_pcm16, wav_bytes
from .base import AdapterError, BatchResult, api_key


class _HttpBatch:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        t = cfg.get("timeouts", {})
        self._timeout = httpx.Timeout(t.get("batch_request_s", 30.0),
                                      connect=t.get("connect_s", 10.0))
        self._key = api_key(cfg)
        limits = httpx.Limits(max_connections=int(cfg.get("max_connections", 256)))
        self._client = httpx.AsyncClient(timeout=self._timeout, limits=limits)

    def _headers(self, context: dict) -> dict:
        h = {}
        if self._key:
            h["Authorization"] = f"Bearer {self._key}"
        for k, v in (self.cfg.get("extra_headers") or {}).items():
            h[k] = str(v).format(**context)
        return h

    def _audio(self, pcm: bytes, sr: int) -> tuple[bytes, int]:
        need = self.cfg.get("required_sample_rate")
        if need and need != sr:   # e.g. Nemotron Transcribe: 16 kHz only
            pcm = to_pcm16(resample(from_pcm16(pcm), sr, int(need)))
            sr = int(need)
        return wav_bytes(pcm, sr), sr

    async def _post(self, url: str, context: dict, **kw) -> tuple[httpx.Response, int, int, int]:
        sent = now_ns()
        try:
            async with self._client.stream("POST", url, headers=self._headers(context), **kw) as r:
                first = None
                chunks = []
                async for c in r.aiter_bytes():
                    if first is None:
                        first = now_ns()
                    chunks.append(c)
                done = now_ns()
                r._content = b"".join(chunks)
        except httpx.TimeoutException as e:
            raise AdapterError(f"timeout: {type(e).__name__}") from e
        except httpx.HTTPError as e:
            raise AdapterError(f"http error: {e}") from e
        if r.status_code >= 400:
            raise AdapterError(f"HTTP {r.status_code}: {r.content[:200]!r}",
                               http_status=r.status_code, retryable=r.status_code in (429, 503))
        return r, sent, first or done, done

    async def aclose(self):
        await self._client.aclose()


class OpenAIBatchAdapter(_HttpBatch):
    """POST {base_url}/audio/transcriptions, multipart."""

    async def transcribe(self, audio_pcm: bytes, sample_rate: int, context: dict) -> BatchResult:
        wav, _ = self._audio(audio_pcm, sample_rate)
        data = {"model": self.cfg["model"], **{k: str(v) for k, v in
                                               (self.cfg.get("params") or {}).items()}}
        r, sent, first, done = await self._post(
            f"{self.cfg['base_url'].rstrip('/')}/audio/transcriptions", context,
            data=data, files={"file": ("audio.wav", wav, "audio/wav")})
        body = r.json()
        return BatchResult(text=body.get("text", ""), request_sent_ns=sent, first_byte_ns=first,
                           done_ns=done, http_status=r.status_code,
                           usage=body.get("usage") or {}, raw=body)


class ChatAudioAdapter(_HttpBatch):
    """POST {base_url}/chat/completions with an audio data-URI content part."""

    async def transcribe(self, audio_pcm: bytes, sample_rate: int, context: dict) -> BatchResult:
        wav, _ = self._audio(audio_pcm, sample_rate)
        uri = "data:audio/wav;base64," + base64.b64encode(wav).decode()
        content = [{"type": "audio_url", "audio_url": {"url": uri}}]
        if self.cfg.get("prompt"):
            content.append({"type": "text", "text": self.cfg["prompt"]})
        payload = {"model": self.cfg["model"], "temperature": 0,
                   "messages": [{"role": "user", "content": content}],
                   **(self.cfg.get("params") or {})}
        r, sent, first, done = await self._post(
            f"{self.cfg['base_url'].rstrip('/')}/chat/completions", context, json=payload)
        body = r.json()
        text = (body.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        return BatchResult(text=text.strip(), request_sent_ns=sent, first_byte_ns=first,
                           done_ns=done, http_status=r.status_code,
                           usage=body.get("usage") or {}, raw=body)
