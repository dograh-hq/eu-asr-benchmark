"""asr-bench: ASR benchmark harness for real-time voice agents."""
import sys as _sys

try:  # Pipecat logs every VAD load at DEBUG; keep run output readable.
    from loguru import logger as _logger
    _logger.remove()
    _logger.add(_sys.stderr, level="WARNING")
except ImportError:  # pragma: no cover
    pass

__version__ = "0.1.0"
