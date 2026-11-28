"""Audio decoding, resampling, padding and hashing.

All audio inside the harness is 16-bit little-endian mono PCM. Decoding happens
once at import; runs never touch compressed formats.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


def decode(data: bytes) -> tuple[np.ndarray, int]:
    """Decode any soundfile-readable bytes to float32 mono in [-1, 1]."""
    samples, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return samples.mean(axis=1).astype(np.float32), int(sr)


def resample(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Band-limited resample (soxr VHQ applies the anti-alias filter)."""
    if src_sr == dst_sr:
        return samples.astype(np.float32, copy=False)
    return soxr.resample(samples, src_sr, dst_sr, quality="VHQ").astype(np.float32)


def to_pcm16(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).round().astype("<i2").tobytes()


def from_pcm16(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32767.0


def level(samples: np.ndarray, rms_dbfs: float, peak_dbfs: float) -> tuple[np.ndarray, float]:
    """One gain for the whole clip: bring its RMS to rms_dbfs, then lower the gain if the
    peak would go above peak_dbfs. Returns (audio, gain in dB). Silent input is unchanged.
    Why: some FLEURS recordings peak near -54 dBFS (no speech for the VAD, and not what a
    phone call delivers to a vendor); one fixed level makes every clip comparable."""
    x = samples.astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    peak = float(np.abs(x).max()) if x.size else 0.0
    if rms <= 0.0 or peak <= 0.0:
        return x, 0.0
    gain = 10 ** (rms_dbfs / 20) / rms
    gain = min(gain, 10 ** (peak_dbfs / 20) / peak)
    return (x * gain).astype(np.float32), round(20 * np.log10(gain), 2)


def pad_silence(samples: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    pad = np.zeros(int(round(seconds * sr)), dtype=np.float32)
    return np.concatenate([samples.astype(np.float32), pad])


def write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(samples, -1.0, 1.0), sr, subtype="PCM_16")


def read_pcm16(path: Path) -> tuple[bytes, int]:
    """Read a 16-bit mono WAV written by `write_wav` as raw PCM bytes."""
    samples, sr = sf.read(str(path), dtype="int16", always_2d=True)
    return samples[:, 0].astype("<i2").tobytes(), int(sr)


def wav_bytes(pcm: bytes, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.frombuffer(pcm, dtype="<i2"), sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
