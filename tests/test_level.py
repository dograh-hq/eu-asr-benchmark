"""Clip levelling (datasets.audio.level) and its opt-in use in the importer."""
import io
import wave

import numpy as np

from asr_bench.datasets import audio as A
from asr_bench.datasets.importer import RawRow, import_dataset


def _db(x):
    return 20 * np.log10(float(np.sqrt(np.mean(np.square(x.astype(np.float64))))))


def test_quiet_clip_brought_to_target_rms():
    t = np.arange(16000) / 16000
    x = (0.002 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)   # peak -54 dBFS
    y, g = A.level(x, rms_dbfs=-23, peak_dbfs=-1)
    assert abs(_db(y) - (-23)) < 0.01
    assert g > 0


def test_peak_cap_wins_over_rms_target():
    x = np.zeros(16000, dtype=np.float32)
    x[100] = 0.5                                  # one spike, tiny RMS
    y, _ = A.level(x, rms_dbfs=-23, peak_dbfs=-1)
    assert abs(float(np.abs(y).max()) - 10 ** (-1 / 20)) < 1e-4


def test_silence_unchanged():
    x = np.zeros(800, dtype=np.float32)
    y, g = A.level(x, rms_dbfs=-23, peak_dbfs=-1)
    assert g == 0.0 and not y.any()


def _wav(x, rate=16000) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(A.to_pcm16(x))
    return b.getvalue()


def _rows():
    t = np.arange(16000) / 16000
    yield RawRow("a", _wav((0.002 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)), "x", {}, lang="en")


def test_importer_levels_only_when_configured(tmp_path):
    base = {"name": "t", "conditions": ["native"]}
    off = import_dataset(dict(base), tmp_path / "off", rows=_rows())
    on = import_dataset({**base, "level": {"rms_dbfs": -23, "peak_dbfs": -1}}, tmp_path / "on", rows=_rows())
    assert "level" not in off["params"] and on["params"]["level"] == {"rms_dbfs": -23.0, "peak_dbfs": -1.0}
    assert off["hash"] != on["hash"]
    pcm_off, _ = A.read_pcm16(tmp_path / "off" / "audio/native/a.wav")
    pcm_on, _ = A.read_pcm16(tmp_path / "on" / "audio/native/a.wav")
    assert np.abs(A.from_pcm16(pcm_on)).max() > 50 * np.abs(A.from_pcm16(pcm_off)).max()
