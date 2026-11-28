"""SQLite results store, and the writer thread that keeps disk off the event loop.

    event loop (timing)          writer thread
    ------------------           -------------
    store.put(table, row)  --->  queue.Queue  ---> executemany, batched, WAL
         (non-blocking)                             commit every batch
    await store.flush()    --->  waits until the queue is drained   [D16]

Identity [D26]:
    config_id = sha256(resolved model config)    80 ms and 560 ms differ
    results key = (run, config_id, sample, condition, level, repeat, attempt)
    score_id    = one scoring pass (normalizer, judge, annotations, scorer versions)
"""
from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import queue
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, created_utc TEXT, run_config TEXT, dataset_name TEXT,
  dataset_hash TEXT, stop_secs REAL, instance TEXT, clock TEXT, network TEXT,
  calibration TEXT, validity TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS model_configs (
  config_id TEXT PRIMARY KEY, key TEXT, config TEXT
);
CREATE TABLE IF NOT EXISTS samples (
  dataset_hash TEXT, sample_id TEXT, manifest TEXT, PRIMARY KEY (dataset_hash, sample_id)
);
CREATE TABLE IF NOT EXISTS results (
  run_id TEXT, config_id TEXT, sample_id TEXT, condition TEXT, level REAL,
  repeat INTEGER, attempt INTEGER, phase TEXT, status TEXT, error TEXT,
  http_status INTEGER, text TEXT, endpoint_path TEXT, cost_usd REAL,
  timestamps TEXT, events TEXT, raw BLOB,
  PRIMARY KEY (run_id, config_id, sample_id, condition, level, repeat, attempt)
);
CREATE TABLE IF NOT EXISTS vad_events (
  run_id TEXT, config_id TEXT, sample_id TEXT, condition TEXT, level REAL, repeat INTEGER,
  kind TEXT, audio_offset_s REAL, enqueue_ns INTEGER, start_ns INTEGER, finish_ns INTEGER,
  callback_ns INTEGER
);
CREATE TABLE IF NOT EXISTS system_metrics (
  run_id TEXT, t_ns INTEGER, level REAL, phase TEXT, cpu_pct REAL, mem_mb REAL,
  sockets INTEGER, loop_lag_max_ms REAL, active_streams INTEGER, net_sent INTEGER,
  net_recv INTEGER
);
CREATE TABLE IF NOT EXISTS scores (
  score_id TEXT PRIMARY KEY, run_id TEXT, created_utc TEXT, versions TEXT
);
CREATE TABLE IF NOT EXISTS wer_metrics (
  score_id TEXT, config_id TEXT, sample_id TEXT, condition TEXT, level REAL, repeat INTEGER,
  ref_words INTEGER, sub INTEGER, del INTEGER, ins INTEGER, wer REAL, hyp_norm TEXT, ref_norm TEXT,
  PRIMARY KEY (score_id, config_id, sample_id, condition, level, repeat)
);
CREATE TABLE IF NOT EXISTS semantic_wer (
  score_id TEXT, config_id TEXT, sample_id TEXT, condition TEXT, level REAL, repeat INTEGER,
  judge TEXT, ref_words INTEGER, errors INTEGER, wer REAL,
  PRIMARY KEY (score_id, config_id, sample_id, condition, level, repeat, judge)
);
CREATE TABLE IF NOT EXISTS semantic_wer_traces (
  score_id TEXT, config_id TEXT, sample_id TEXT, condition TEXT, level REAL, repeat INTEGER,
  judge TEXT, trace TEXT
);
CREATE TABLE IF NOT EXISTS wer_variants (
  score_id TEXT, config_id TEXT, sample_id TEXT, condition TEXT, level REAL, repeat INTEGER,
  variant TEXT, ref_units INTEGER, sub INTEGER, del INTEGER, ins INTEGER,
  PRIMARY KEY (score_id, config_id, sample_id, condition, level, repeat, variant)
);
CREATE TABLE IF NOT EXISTS entity_results (
  score_id TEXT, config_id TEXT, sample_id TEXT, condition TEXT, level REAL, repeat INTEGER,
  entity_type TEXT, ref_text TEXT, hyp_text TEXT, correct INTEGER, missing INTEGER, cer REAL
);
""" + """
-- Failure attribution (added later; NEW tables only, existing tables untouched).
-- Vendor evidence for every failed session, keyed exactly like `results`.
CREATE TABLE IF NOT EXISTS session_evidence (
  run_id TEXT, config_id TEXT, sample_id TEXT, condition TEXT, level REAL,
  repeat INTEGER, attempt INTEGER, status TEXT, t_start_ns INTEGER, t_end_ns INTEGER,
  error_text TEXT, http_status INTEGER, ws_close_code INTEGER, ws_close_reason TEXT,
  request_id TEXT, exception_type TEXT, detail TEXT,
  PRIMARY KEY (run_id, config_id, sample_id, condition, level, repeat, attempt)
);
-- Live network samples: TCP (+TLS) connect time to each model host and a neutral host.
CREATE TABLE IF NOT EXISTS net_samples (
  run_id TEXT, t_ns INTEGER, target TEXT, role TEXT, host TEXT, port INTEGER, tls INTEGER,
  tcp_ms REAL, tls_ms REAL, ok INTEGER, error TEXT
);
-- Post-run labels (attribution.py); recomputable, replaced on every `score`/`attribute`.
CREATE TABLE IF NOT EXISTS failure_attribution (
  run_id TEXT, config_id TEXT, sample_id TEXT, condition TEXT, level REAL,
  repeat INTEGER, attempt INTEGER, status TEXT, label TEXT, rule TEXT, detail TEXT,
  PRIMARY KEY (run_id, config_id, sample_id, condition, level, repeat, attempt)
);
CREATE TABLE IF NOT EXISTS run_attribution (
  run_id TEXT PRIMARY KEY, computed_utc TEXT, valid INTEGER, summary TEXT
);
"""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_id(model_config: dict) -> str:
    """Immutable identity of a fully resolved model config [D26]."""
    return hashlib.sha256(canonical_json(model_config).encode()).hexdigest()[:16]


def gz(obj: Any) -> bytes:
    return gzip.compress(canonical_json(obj).encode())


def ungz(blob: bytes | None) -> Any:
    return None if blob is None else json.loads(gzip.decompress(blob))


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    return conn


class Store:
    """Write-behind store. `put` never blocks the event loop on disk."""

    _STOP = object()

    def __init__(self, path: Path, batch: int = 200):
        self.path = path
        self.batch = batch
        self._q: queue.Queue = queue.Queue()
        self._written: dict[str, int] = {}
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="asr-bench-writer", daemon=True)
        self._thread.start()

    def put(self, table: str, row: dict) -> None:
        if self._error:
            raise RuntimeError("writer thread failed") from self._error
        self._q.put((table, row))

    def _run(self) -> None:
        conn = connect(self.path)
        try:
            while True:
                item = self._q.get()
                items = [item]
                while len(items) < self.batch:
                    try:
                        items.append(self._q.get_nowait())
                    except queue.Empty:
                        break
                stop = any(i is self._STOP for i in items)
                rows = [i for i in items if i is not self._STOP and not isinstance(i, threading.Event)]
                by_table: dict[tuple, list] = {}
                for table, row in rows:
                    by_table.setdefault((table, tuple(row)), []).append(tuple(row.values()))
                for (table, cols), values in by_table.items():
                    sql = (f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) "
                           f"VALUES ({','.join('?' * len(cols))})")
                    conn.executemany(sql, values)
                    self._written[table] = self._written.get(table, 0) + len(values)
                conn.commit()
                for i in items:
                    if isinstance(i, threading.Event):
                        i.set()
                for _ in items:
                    self._q.task_done()
                if stop:
                    return
        except BaseException as e:   # surfaced on the next put/flush
            self._error = e
        finally:
            conn.close()

    def flush_sync(self, timeout: float = 60.0) -> None:
        ev = threading.Event()
        self._q.put(ev)
        if not ev.wait(timeout):
            raise TimeoutError("writer did not flush")
        if self._error:
            raise RuntimeError("writer thread failed") from self._error

    async def flush(self, timeout: float = 60.0) -> None:
        await asyncio.to_thread(self.flush_sync, timeout)

    def written(self, table: str) -> int:
        return self._written.get(table, 0)

    def close(self) -> None:
        self._q.put(self._STOP)
        self._thread.join(timeout=60)
        if self._error:
            raise RuntimeError("writer thread failed") from self._error
