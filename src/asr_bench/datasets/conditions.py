"""Audio conditions: how a clip sounds after the phone network, applied once at import.

    native          as published, capped at 16 kHz            (importer)
    tel8k           anti-aliased resample to 8 kHz            (importer, English runs)
    twilio-eu       8 kHz -> G.711 A-law -> μ-law             EU landline into a Twilio bot:
                                                               Europe is A-law, Twilio Media
                                                               Streams always deliver μ-law
    mobile-twilio   8 kHz -> AMR-NB 12.2 -> A-law -> μ-law    mobile caller into a Twilio bot
    wideband        16 kHz -> AMR-WB 12.65 -> 16 kHz L16      Telnyx/Vonage wideband leg

G.711 is implemented here (Sun reference algorithm, bit-exact with CPython's
audioop; checked in tests). AMR needs an ffmpeg built with libopencore_amrnb and
libvo_amrwbenc (static Linux builds and gyan.dev Windows "full" builds have both);
set ASR_BENCH_FFMPEG to its path if it is not on PATH. Every condition is
deterministic, so re-importing gives the same bytes and the same dataset hash.
Bump a condition's version string on any change: it is part of the dataset hash.
"""
from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np

from . import audio as A

VERSIONS = {
    "twilio-eu": "8k g711a>g711u v1",
    "mobile-twilio": "8k amrnb12.2>g711a>g711u v1",
    "wideband": "16k amrwb12.65 v1",
}
NEEDS_FFMPEG = {"mobile-twilio", "wideband"}

_A_SEG = np.array([0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF])
_U_SEG = np.array([0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF])
_U_BIAS, _U_CLIP = 0x84, 8159


def lin2alaw(pcm: np.ndarray) -> np.ndarray:
    """int16 -> A-law bytes (uint8)."""
    v = pcm.astype(np.int32) >> 3
    neg = v < 0
    mask = np.where(neg, 0x55, 0xD5)
    v = np.where(neg, -v - 1, v)
    seg = np.searchsorted(_A_SEG, v, side="left")
    shift = np.where(seg < 2, 1, seg)
    aval = (np.minimum(seg, 7) << 4) | ((v >> shift) & 0xF)
    aval = np.where(seg >= 8, 0x7F, aval)
    return (aval ^ mask).astype(np.uint8)


def alaw2lin(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.int32) ^ 0x55
    t = (a & 0xF) << 4
    seg = (a & 0x70) >> 4
    t = np.where(seg == 0, t + 8, t + 0x108)
    t = np.where(seg > 1, t << np.maximum(seg - 1, 0), t)
    return np.where(a & 0x80, t, -t).astype(np.int16)


def lin2ulaw(pcm: np.ndarray) -> np.ndarray:
    v = pcm.astype(np.int32) >> 2
    neg = v < 0
    mask = np.where(neg, 0x7F, 0xFF)
    v = np.minimum(np.where(neg, -v, v), _U_CLIP) + (_U_BIAS >> 2)
    seg = np.searchsorted(_U_SEG, v, side="left")
    uval = (np.minimum(seg, 7) << 4) | ((v >> (np.minimum(seg, 7) + 1)) & 0xF)
    uval = np.where(seg >= 8, 0x7F, uval)
    return (uval ^ mask).astype(np.uint8)


def ulaw2lin(u: np.ndarray) -> np.ndarray:
    u = ~u.astype(np.int32) & 0xFF
    t = (((u & 0xF) << 3) + _U_BIAS) << ((u & 0x70) >> 4)
    return np.where(u & 0x80, _U_BIAS - t, t - _U_BIAS).astype(np.int16)


def _f2i(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) * 32767.0).round().astype(np.int16)


def _i2f(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 32767.0


def g711_chain(x: np.ndarray) -> np.ndarray:
    """A-law then μ-law round trips (float in, float out, same rate)."""
    a = alaw2lin(lin2alaw(_f2i(x)))
    return _i2f(ulaw2lin(lin2ulaw(a)))


def ffmpeg_path() -> str:
    p = os.environ.get("ASR_BENCH_FFMPEG") or shutil.which("ffmpeg")
    if not p:
        raise RuntimeError("ffmpeg not found: conditions mobile-twilio and wideband need an ffmpeg "
                           "with libopencore_amrnb and libvo_amrwbenc (set ASR_BENCH_FFMPEG)")
    return p


def _ff(args: list[str], data: bytes) -> bytes:
    r = subprocess.run([ffmpeg_path(), "-hide_banner", "-loglevel", "error", *args],
                       input=data, capture_output=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode(errors='replace')[:400]}")
    return r.stdout


def amr_roundtrip(x: np.ndarray, sr: int, wide: bool) -> np.ndarray:
    """Encode with AMR-NB 12.2 (8 kHz) or AMR-WB 12.65 (16 kHz) and decode back."""
    pcm = _f2i(x).astype("<i2").tobytes()
    enc = ["-c:a", "libvo_amrwbenc", "-b:a", "12.65k", "-f", "amr"] if wide else \
          ["-c:a", "libopencore_amrnb", "-b:a", "12.2k", "-f", "amr"]
    amr = _ff(["-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", *enc, "pipe:1"], pcm)
    out = _ff(["-f", "amr", "-i", "pipe:0", "-f", "s16le", "-ar", str(sr), "-ac", "1", "pipe:1"], amr)
    y = _i2f(np.frombuffer(out, dtype="<i2"))
    n = len(x)                                    # codec framing may add or trim a few samples
    return y[:n] if len(y) >= n else np.concatenate([y, np.zeros(n - len(y), np.float32)])


def apply(name: str, x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Render condition `name` from decoded source audio (float32 mono at sr)."""
    if name == "twilio-eu":
        y = A.resample(x, sr, 8000)
        return g711_chain(y), 8000
    if name == "mobile-twilio":
        y = A.resample(x, sr, 8000)
        return g711_chain(amr_roundtrip(y, 8000, wide=False)), 8000
    if name == "wideband":
        y = A.resample(x, sr, 16000)
        return amr_roundtrip(y, 16000, wide=True), 16000
    raise ValueError(f"unknown condition {name!r}; known: native, tel8k, {', '.join(VERSIONS)}")
