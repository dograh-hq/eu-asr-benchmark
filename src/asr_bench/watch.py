"""Watch a running benchmark for vendor failures and spend; tell the user on Telegram.

    results/eu.sqlite (read-only, mode=ro, reopened every poll)
        ──► newest run of a config name (or one run_id)
        ──► new `results` rows since the last poll (by rowid; never `text`, never `raw`)
              per vendor: ok/error, rolling error window, consecutive errors,
              error class (auth, payment, rate_limit, timeout, 5xx, other), cost
        ──► system_metrics (loop lag), run process (psutil), disk free
        ──► active problems ──► de-duplicate ──► one message per poll
        ──► Telegram Bot API (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID) + always a log file

    after the run finishes: follow its `asr-bench score <run_id> --judge` step
        judge-status-<run_id>.json beside the DB (scoring.JudgeStatus): state, spend vs
        --judge-max-usd, items judged/planned, batches sent/ended, failure messages
        results/judge-gate/*.json written since the run started: judge-gate spend
        combined total = vendor spend + judge spend + gate spend vs the overall budget

It only reads. It never writes the database, never stops the run, never touches the
machine. Messages carry vendor names, counts, error classes, costs and a short error
snippet scrubbed of keys, tokens and URL query strings; never transcripts or audio.

De-duplication: a problem is alerted when it starts, repeated at most every
`realert_min` while it lasts, and a one-line "cleared" note is sent when it ends.
Cost thresholds are sent once each.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import sqlite3
import statistics
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]

ERROR_CLASSES = ("auth", "payment", "rate_limit", "timeout", "5xx", "other")


# ------------------------------------------------------------------ thresholds
@dataclass
class Thresholds:
    consecutive: int = 5              # K consecutive errors on one vendor
    window: int = 50                  # rolling window of a vendor's latest sessions
    window_min_n: int = 20            # judge the error rate only once the window has this many
    error_rate: float = 0.10          # > this share of errors in the window
    burst_429: int = 5                # this many 429s ...
    burst_min: float = 10.0           # ... within this many minutes
    event_min: float = 15.0           # an auth/payment error stays "active" this long
    cost_steps: tuple = (0.5, 0.8, 0.95)   # of max_usd, each sent once
    vendor_over: float = 0.25         # vendor cost > (1 + this) x its projection so far
    vendor_over_min_usd: float = 0.25  # ... and at least this many dollars spent by it
    stall_min: float = 15.0           # no new sessions for this long
    disk_gb: float = 2.0              # free space under this (filesystem of the DB)
    lag_ms: float = 50.0              # median per-second loop-lag max of the last poll
    realert_min: float = 30.0         # repeat an ongoing problem at most this often
    digest_h: float = 2.0             # status digest interval
    eta_min: float = 30.0             # pace window for the ETA
    judge_steps: tuple = (0.5, 0.8, 0.95)  # of the judge cap (--judge-max-usd), each sent once
    budget_usd: float = 130.47        # overall budget: vendors + judge + judge gate
    budget_steps: tuple = (0.8, 0.95)  # of budget_usd, each sent once
    judge_err_n: int = 5              # rate-limit/overload/invalid-JSON judge failures in event_min
    score_wait_h: float = 24.0        # after the run ends, wait this long for scoring to start


# ------------------------------------------------------------------ classify / scrub
_PAY = re.compile(r"\b402\b|payment|insufficient|credit|billing|balance|prepaid|quota|"
                  r"out of funds|subscription ?(is )?disabled|trial (has )?(ended|expired)|"
                  r"plan and billing", re.I)
_PAY_429 = re.compile(r"insufficient|credit|billing|balance|payment|prepaid|out of funds", re.I)
_AUTH = re.compile(r"\b40[13]\b|unauthori[sz]ed|forbidden|invalid[ _-]?(api[ _-]?)?key|"
                   r"api key not valid|authenticat|permission denied|access denied|"
                   r"invalid (token|credentials)", re.I)
_RATE = re.compile(r"\b429\b|rate[ _-]?limit|too many requests|resource[ _-]?exhausted|"
                   r"throttl|concurrency limit", re.I)
_5XX = re.compile(r"\b5\d\d\b|internal server error|bad gateway|service unavailable|"
                  r"gateway time-?out|overloaded", re.I)
_TIMEOUT = re.compile(r"time-?d? ?out|timeout", re.I)


def classify_error(status: str | None, http_status: int | None, text: str | None) -> str:
    """Error class of one failed session, from its status, HTTP status and error text."""
    t = text or ""
    if http_status in (401, 403):
        return "payment" if _PAY.search(t) and not _AUTH.search(t.replace(str(http_status), "")) \
            else "auth"
    if http_status == 402:
        return "payment"
    if http_status == 429:
        return "payment" if _PAY_429.search(t) else "rate_limit"
    if http_status is not None and 500 <= http_status <= 599:
        return "5xx"
    if http_status == 408:
        return "timeout"
    if status == "no_final_stop":
        return "other"                 # live VAD / harness, not the vendor
    if _PAY.search(t):
        return "payment"
    if _AUTH.search(t):
        return "auth"
    if _RATE.search(t):
        return "rate_limit"
    if _5XX.search(t):
        return "5xx"
    if status in ("timeout", "vendor_stall") or _TIMEOUT.search(t):
        return "timeout"
    return "other"


def classify_judge_error(text: str | None) -> str:
    """Class of one judge failure message (Anthropic API / Batch API / reply parsing)."""
    t = text or ""
    if re.search(r"credit balance|no credits|billing|insufficient|\b402\b", t, re.I):
        return "payment"
    if re.search(r"\b40[13]\b|authentication|x-api-key|permission|unauthori[sz]ed|forbidden", t, re.I):
        return "auth"
    if re.search(r"\b429\b|rate[ _-]?limit|too many requests", t, re.I):
        return "rate_limit"
    if re.search(r"overloaded|\b5\d\d\b|internal server error|service unavailable", t, re.I):
        return "overloaded"
    if re.search(r"BatchItemFailed|batch request|expired|errored|canceled|cancelled", t, re.I):
        return "batch"
    if re.search(r"unparsable|json|parse", t, re.I):
        return "invalid_json"
    if re.search(r"time-?d? ?out|timeout", t, re.I):
        return "timeout"
    return "other"


_SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIALS?)$", re.I)


def env_secrets() -> list[str]:
    """Values of every *_KEY / *_TOKEN / *_SECRET environment variable (scrubbed verbatim)."""
    return [v for k, v in os.environ.items() if _SECRET_NAME.search(k) and v and len(v) >= 8]


def _long_token(m: re.Match) -> str:
    w = m.group(0)
    return "[redacted]" if len(w) >= 32 or re.search(r"\d", w) else w


def scrub(text: str | None, limit: int = 160, secrets: list[str] | None = None) -> str:
    """A short error snippet with anything that looks like a key, token or query string removed."""
    s = str(text or "")
    for sec in sorted(secrets if secrets is not None else env_secrets(), key=len, reverse=True):
        if sec and len(sec) >= 8:
            s = s.replace(sec, "[redacted]")
    s = re.sub(r"\?[^\s\"'<>]*", "?[query removed]", s)                     # URL query strings
    s = re.sub(r"(?i)\b(bearer|basic|token)\s+[A-Za-z0-9._~+/=-]{6,}", r"\1 [redacted]", s)
    s = re.sub(r"(?i)((?:x-)?(?:goog-)?(?:api[_-]?key|apikey|key|token|secret|password|passwd|"
               r"authorization|auth|signature|sig|credential)s?[\"']?\s*[=:]\s*)"
               r"(?:bearer\s+|basic\s+|token\s+)?[\"']?[^\s\"',;&}]+", r"\1[redacted]", s)
    s = re.sub(r"\b(?:sk|pk|rk|xai|gsk)[-_][A-Za-z0-9_-]{6,}", "[redacted]", s)
    s = re.sub(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*", "[redacted]", s)  # JWT
    s = re.sub(r"\bAIza[0-9A-Za-z_-]{20,}", "[redacted]", s)                 # Google API key
    s = re.sub(r"[A-Za-z0-9_+/=-]{24,}", _long_token, s)                     # opaque tokens
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= limit else s[: limit - 3] + "..."


# ------------------------------------------------------------------ database
def open_ro(db: Path, timeout: float = 10.0) -> sqlite3.Connection:
    """Read-only connection (URI mode=ro). WAL readers do not block the writer."""
    uri = Path(db).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
    return conn


def _tables(conn) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _run_name(run_config: str | None) -> str | None:
    try:
        return json.loads(run_config or "{}").get("name")
    except (ValueError, AttributeError):
        return None


def find_run(conn, name: str | None = None, run_id: str | None = None) -> sqlite3.Row | None:
    """The run to follow: that run_id, or the newest run (run_ids sort by start time) of a name."""
    if run_id:
        return conn.execute("SELECT run_id, created_utc, run_config, status, validity FROM runs "
                            "WHERE run_id=?", (run_id,)).fetchone()
    best = None
    for r in conn.execute("SELECT run_id, created_utc, run_config, status, validity FROM runs "
                          "ORDER BY run_id"):
        if name is None or _run_name(r["run_config"]) == name:
            best = r
    return best


def run_ids_of(conn, name: str | None) -> set[str]:
    return {r[0] for r in conn.execute("SELECT run_id, run_config FROM runs")
            if name is None or _run_name(r[1]) == name}


# ------------------------------------------------------------------ plan (expected work)
def plan_expectation(run_config: dict) -> dict[str, dict]:
    """{vendor key: {"sessions": expected sustain sessions, "usd": projected cost or None}}
    from the run's stored config, the dataset manifest and today's model configs. Needs the
    dataset on this machine; the watcher works without it (no ETA or projection)."""
    from .metrics.cost import estimate_cost
    from .runner import RunConfig, level_samples, plan
    rc = RunConfig.model_validate(run_config)
    p = plan(rc)
    out: dict[str, dict] = {}
    for u in p.units:
        key = u.model["key"]
        n = 0
        for cond in rc.conditions:
            for level in rc.levels:
                if cond in rc.level_conditions(level):
                    n += len(level_samples(u.samples, rc.level_per_lang(level), rc.load.seed)) \
                        * rc.repeats
        usd, _ = estimate_cost(rc, u.samples, [u.model])
        e = out.setdefault(key, {"sessions": 0, "usd": 0.0})
        e["sessions"] += n
        e["usd"] = None if (usd is None or e["usd"] is None) else e["usd"] + usd
    return out


# ------------------------------------------------------------------ process / disk
def _is_run_cmd(cmd: list[str], names: set[str]) -> bool:
    """`... asr-bench run <config>` (or `python -m asr_bench[.cli] run <config>`) whose config
    file is one of `names`. `asr-bench watch ...` never matches, even under `uv run`."""
    for i, tok in enumerate(cmd):
        base = os.path.basename(tok).lower()
        if base in ("asr-bench", "asr-bench.exe", "asr_bench", "asr_bench.cli", "asr_bench.cli:app"):
            rest = cmd[i + 1:]
            if rest and rest[0] == "run":
                return any(os.path.basename(t) in names for t in rest[1:])
    return False


def _is_score_cmd(cmd: list[str], run_id: str) -> bool:
    """`... asr-bench score <run_id> ...`; never `asr-bench watch --run-id <run_id>`."""
    for i, tok in enumerate(cmd):
        base = os.path.basename(tok).lower()
        if base in ("asr-bench", "asr-bench.exe", "asr_bench", "asr_bench.cli", "asr_bench.cli:app"):
            rest = cmd[i + 1:]
            return bool(rest) and rest[0] == "score" and run_id in rest[1:]
    return False


def _own_pids() -> set[int]:
    import psutil
    me = {os.getpid()}
    try:
        me |= {p.pid for p in psutil.Process().parents()}
    except psutil.Error:
        pass
    return me


def _scan(match: Callable[[list[str]], bool]) -> list[int]:
    import psutil
    me, pids = _own_pids(), []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.info["pid"] not in me and match(p.info.get("cmdline") or []):
                pids.append(p.info["pid"])
        except (psutil.Error, TypeError):
            continue
    return pids


def find_score_processes(run_id: str) -> list[int]:
    """PIDs of `asr-bench score <run_id>` (excluding this process and its ancestors)."""
    return _scan(lambda cmd: _is_score_cmd(cmd, run_id))


def find_run_processes(name: str, config_path: str | None = None) -> list[int]:
    """PIDs of `asr-bench run` for this config, excluding this process and its ancestors."""
    names = {f"{name}.yaml", f"{name}.yml"}
    if config_path:
        names.add(os.path.basename(str(config_path)))
    return _scan(lambda cmd: _is_run_cmd(cmd, names))


def gate_spend(gate_dir: Path, since_utc: str | None) -> float:
    """USD of judge-gate results (results/judge-gate/*.json) written at or after since_utc."""
    total = 0.0
    try:
        files = list(Path(gate_dir).glob("*.json"))
    except OSError:
        return 0.0
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or not isinstance(d.get("usd"), (int, float)):
            continue
        if since_utc and str(d.get("utc") or "") < since_utc:
            continue
        total += float(d["usd"])
    return total


def run_start_utc(run_id: str | None) -> str | None:
    """Run ids start with the UTC start time (%Y%m%dT%H%M%SZ); as an ISO string."""
    try:
        t = datetime.strptime((run_id or "")[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return t.isoformat()


def socket_host() -> str:
    return socket.gethostname()


def disk_free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 2**30


# ------------------------------------------------------------------ notifier
class Notifier:
    """Telegram if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set; every message also goes to
    the log file. Without them (or with dry_run) messages are logged and echoed only."""

    API = "https://api.telegram.org/bot{token}/sendMessage"

    def __init__(self, log_path: Path, dry_run: bool = False, echo: Callable[[str], None] = print,
                 token: str | None = None, chat_id: str | None = None, post=None):
        self.log_path = Path(log_path)
        self.dry_run = dry_run
        self.echo = echo
        self.token = token if token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id if chat_id is not None else os.environ.get("TELEGRAM_CHAT_ID", "")
        self._post = post
        self._warned = False

    @property
    def telegram(self) -> bool:
        return bool(self.token and self.chat_id) and not self.dry_run

    def log(self, line: str) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                f.write(f"--- {stamp}\n{line}\n")
        except OSError:
            pass

    def send(self, text: str) -> bool:
        self.log(text)
        if self.dry_run:
            self.echo(text)
            return False
        if not (self.token and self.chat_id):
            if not self._warned:
                self._warned = True
                msg = (f"watch: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set; alerts go to "
                       f"{self.log_path} only")
                self.echo(msg)
                self.log(msg)
            self.echo(text)
            return False
        ok = True
        for chunk in _chunks(text, 4000):
            ok = self._send_one(chunk) and ok
        return ok

    def _send_one(self, text: str) -> bool:
        body = {"chat_id": self.chat_id, "text": text, "disable_web_page_preview": True}
        last = ""
        for attempt in range(3):
            try:
                if self._post is not None:
                    code, payload = self._post(body)
                else:
                    import httpx
                    r = httpx.post(self.API.format(token=self.token), json=body, timeout=20)
                    code, payload = r.status_code, (r.text or "")[:300]
                if code == 200:
                    return True
                last = f"HTTP {code}: {payload}"
                if code == 429 or code >= 500:
                    time.sleep(2 * (attempt + 1))
                    continue
                break
            except Exception as e:      # network; the exception text can hold the bot URL
                last = f"{type(e).__name__}: {e}"
                time.sleep(2 * (attempt + 1))
        msg = "watch: Telegram send failed: " + scrub(last, 200, [self.token, *env_secrets()])
        self.echo(msg)
        self.log(msg)
        return False


def _chunks(text: str, n: int) -> list[str]:
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > n:
            out.append(line[:n])
            line = line[n:]
        if len(cur) + len(line) > n:
            out.append(cur)
            cur = ""
        cur += line
    if cur or not out:
        out.append(cur)
    return out


# ------------------------------------------------------------------ state
@dataclass
class Vendor:
    name: str
    ok: int = 0
    err: int = 0
    cost: float = 0.0
    done: int = 0                       # sustain sessions, first attempt (progress)
    consec: int = 0
    classes: Counter = field(default_factory=Counter)
    window: deque = None                # (is_error, class) of the latest sessions
    events: deque = field(default_factory=lambda: deque(maxlen=500))   # (t, class, snippet)
    snippets: dict = field(default_factory=dict)                       # class -> last snippet
    expected: int | None = None
    projected: float | None = None

    def rate(self) -> float:
        return sum(1 for e, _ in self.window if e) / len(self.window) if self.window else 0.0


@dataclass
class Alert:
    key: str
    text: str
    repeat: bool = True                 # re-sent every realert_min while active


class Watcher:
    """One poll = read what is new, update state, return the messages to send."""

    def __init__(self, db: Path, name: str | None = None, run_id: str | None = None,
                 th: Thresholds | None = None, config_path: str | None = None,
                 new_only: bool = False, once: bool = False,
                 planner: Callable[[dict], dict] | None = plan_expectation,
                 procs: Callable[[str, str | None], list[int]] | None = find_run_processes,
                 disk: Callable[[Path], float] | None = disk_free_gb,
                 secrets: list[str] | None = None, follow_judge: bool = True,
                 gate_dir: Path | None = None,
                 score_procs: Callable[[str], list[int]] | None = find_score_processes):
        self.db = Path(db)
        self.follow_judge = follow_judge
        self.gate_dir = Path(gate_dir) if gate_dir else ROOT / "results" / "judge-gate"
        self.score_procs = score_procs
        self.name, self.want_run_id = name, run_id
        self.th = th or Thresholds()
        self.config_path = config_path
        self.new_only, self.once = new_only, once
        self.planner, self.procs, self.disk = planner, procs, disk
        self.secrets = secrets
        self.ignore: set[str] | None = None   # runs present at start (new_only / finished)
        self.run_id: str | None = None
        self.finished = False
        self.read_failures = 0
        self.notes: list[str] = []            # log-only lines (waiting, etc.)
        self._reset()

    def _reset(self):
        self.vendors: dict[str, Vendor] = {}
        self.cids: dict[str, str] = {}
        self.last_rowid = 0
        self.last_lag_rowid = 0
        self.lag_recent: list[float] = []
        self.lag_max = 0.0
        self.max_usd = 0.0
        self.run_name = self.name
        self.status = None
        self.validity: dict = {}
        self.started_t = None
        self.last_progress_t = None
        self.last_digest_t = None
        self.arrivals: deque = deque()        # (t, sessions) for the ETA pace
        self.proc_seen = False
        self.pids: list[int] = []
        self.disk_gb: float | None = None
        self.sent: dict[str, float] = {}      # alert key -> last sent time
        self.titles: dict[str, str] = {}
        self.backfilled = 0
        self.plan_note = ""
        # after the run: its scoring / judge step
        self.run_done_sent = False
        self.run_done_t: float | None = None
        self.judge: dict | None = None        # latest judge-status-<run_id>.json
        self.judge_pass: str | None = None    # started_utc of the pass being followed
        self.judge_baseline: str | None = None  # a pass already over when the run ended
        self.judge_usd: dict[str, float] = {}  # pass -> usd (every pass of this run)
        self.judge_caps: dict[str, float] = {}
        self.judge_err_prev: dict[str, int] = {}
        self.judge_batch_failed_prev = 0
        self.judge_events: deque = deque(maxlen=500)   # (t, class, snippet)
        self.judge_err_classes: Counter = Counter()
        self.score_pids: list[int] = []
        self.score_seen = False
        self.gate_usd = 0.0

    # .................................................................. helpers
    def _v(self, name: str) -> Vendor:
        v = self.vendors.get(name)
        if v is None:
            v = self.vendors[name] = Vendor(name, window=deque(maxlen=self.th.window))
        return v

    @property
    def total_cost(self) -> float:
        return sum(v.cost for v in self.vendors.values())

    @property
    def expected(self) -> int | None:
        if not self.vendors or any(v.expected is None for v in self.vendors.values()
                                   if not v.name.startswith("control:")):
            return None
        return sum(v.expected for v in self.vendors.values() if v.expected is not None)

    @property
    def projected(self) -> float | None:
        ps = [v.projected for v in self.vendors.values() if not v.name.startswith("control:")]
        return None if not ps or any(p is None for p in ps) else sum(ps)

    def _snip(self, text) -> str:
        return scrub(text, 140, self.secrets)

    # .................................................................. poll
    def poll(self, now: float | None = None) -> list[str]:
        now = time.time() if now is None else now
        if not self.db.exists():
            if self.ignore is None:   # no DB at start: nothing is "already there", any run is new
                self.ignore = set()
            self.notes.append(f"waiting: {self.db} does not exist yet")
            return []
        try:
            conn = open_ro(self.db)
        except sqlite3.Error as e:
            return self._read_failed(now, e)
        try:
            msgs = self._poll(conn, now)
            self.read_failures = 0
            return msgs
        except sqlite3.Error as e:     # locked / busy / schema not created yet: try next poll
            return self._read_failed(now, e)
        finally:
            conn.close()

    def _read_failed(self, now, e) -> list[str]:
        self.read_failures += 1
        self.notes.append(f"read failed ({self.read_failures}): {self._snip(e)}")
        if self.read_failures == 5 and self.run_id:
            return [self._header("ALERT") + f"\n- watcher cannot read {self.db.name} for 5 polls: "
                    f"{self._snip(e)}"]
        return []

    def _poll(self, conn, now: float) -> list[str]:
        if "runs" not in _tables(conn):
            if self.ignore is None:   # no runs table at start: any run that appears is new
                self.ignore = set()
            self.notes.append("waiting: no runs table yet")
            return []
        if self.ignore is None:
            self.ignore = set()
            if self.new_only:
                self.ignore = run_ids_of(conn, self.name)
            elif not self.want_run_id and not self.once:
                r = find_run(conn, self.name)
                if r is not None and r["status"] == "done":   # last run already over: wait
                    self.ignore = {r["run_id"]}
        msgs: list[str] = []
        row = find_run(conn, self.name, self.want_run_id)
        if row is None or row["run_id"] in self.ignore:
            self.notes.append(f"waiting for a new run of {self.name or self.want_run_id}")
            return []
        if row["run_id"] != self.run_id:
            if self.run_id is not None and not self.finished:
                msgs.append(self._header("NOTE") + f"\n- a newer run started; stop following "
                            f"{self.run_id}")
            self._start(row, now)
            first = True
        else:
            first = False
        self.status = row["status"]
        try:
            self.validity = json.loads(row["validity"] or "{}") or {}
        except ValueError:
            self.validity = {}
        self._ingest(conn, now, backfill=first)
        self._ingest_lag(conn)
        if self.procs is not None and not self.once:
            self.pids = self.procs(self.run_name or "", self.config_path)
            if self.pids:
                self.proc_seen = True
            elif self.status != "done":       # gone: re-read status (it may just have finished)
                r2 = find_run(conn, None, self.run_id)
                if r2 is not None:
                    self.status = r2["status"]
                    try:
                        self.validity = json.loads(r2["validity"] or "{}") or {}
                    except ValueError:
                        pass
        if self.disk is not None:
            try:
                self.disk_gb = self.disk(self.db.parent)
            except OSError:
                self.disk_gb = None
        self.gate_usd = gate_spend(self.gate_dir, run_start_utc(self.run_id))
        if first:
            self.last_digest_t = now
            head = "START" if self.backfilled == 0 else "START (watcher joined a run in progress)"
            msgs.append(self._header(head) + "\n" + self.status_text(now))
        if self.status == "done" and not self.run_done_sent:
            self.run_done_sent = True
            self.run_done_t = now
            self._read_judge(now, baseline=True)
            msgs.append(self._header("FINISHED") + "\n" + self.status_text(now, final=True)
                        + ("\nnow following its scoring/judge step (asr-bench score "
                           f"{self.run_id} --judge)" if self.follow_judge else ""))
            if not self.follow_judge:
                self.finished = True
                return msgs
        elif self.status == "done":
            self._read_judge(now)
        if self.status == "done":
            done = self._judge_done(now)
            if done:
                msgs.append(done)
                self.finished = True
                return msgs
        alert = self._alerts(now)
        if alert:
            msgs.append(alert)
        if not first and now - self.last_digest_t >= self.th.digest_h * 3600:
            self.last_digest_t = now
            msgs.append(self._header("DIGEST") + "\n" + self.status_text(now))
        return msgs

    def _start(self, row, now: float) -> None:
        self._reset()
        self.run_id = row["run_id"]
        self.finished = False
        self.started_t = self.last_progress_t = now
        try:
            rc = json.loads(row["run_config"] or "{}")
        except ValueError:
            rc = {}
        self.run_name = rc.get("name") or self.name
        self.max_usd = float(rc.get("max_usd") or 0.0)
        if self.planner is not None and rc:
            try:
                for key, e in (self.planner(rc) or {}).items():
                    v = self._v(key)
                    v.expected, v.projected = e.get("sessions"), e.get("usd")
            except (Exception, SystemExit) as e:   # dataset missing on this machine, etc.
                self.plan_note = (f"no plan ({type(e).__name__}; dataset not on this machine?): "
                                  "no ETA or per-vendor projections")

    def _ingest(self, conn, now: float, backfill: bool) -> None:
        tables = _tables(conn)
        for r in conn.execute("SELECT config_id, key, config FROM model_configs"):
            if r["config_id"] not in self.cids:
                try:
                    role = (json.loads(r["config"] or "{}") or {}).get("role")
                except ValueError:
                    role = None
                self.cids[r["config_id"]] = ("control:" if role == "control" else "") + r["key"]
        if "session_evidence" in tables:
            sql = ("SELECT r.rowid AS rid, r.config_id, r.phase, r.status, r.error, r.http_status, "
                   "r.cost_usd, r.attempt, e.error_text AS ev_text, e.http_status AS ev_http, "
                   "e.ws_close_code, e.ws_close_reason FROM results r LEFT JOIN session_evidence e "
                   "ON e.run_id=r.run_id AND e.config_id=r.config_id AND e.sample_id=r.sample_id "
                   "AND e.condition=r.condition AND e.level=r.level AND e.repeat=r.repeat "
                   "AND e.attempt=r.attempt WHERE r.run_id=? AND r.rowid>? ORDER BY r.rowid")
        else:
            sql = ("SELECT rowid AS rid, config_id, phase, status, error, http_status, cost_usd, "
                   "attempt, NULL AS ev_text, NULL AS ev_http, NULL AS ws_close_code, "
                   "NULL AS ws_close_reason FROM results WHERE run_id=? AND rowid>? ORDER BY rowid")
        n = 0
        for r in conn.execute(sql, (self.run_id, self.last_rowid)):
            self.last_rowid = max(self.last_rowid, r["rid"])
            v = self._v(self.cids.get(r["config_id"], r["config_id"][:12]))
            v.cost += r["cost_usd"] or 0.0
            if r["phase"] != "warmup" and (r["attempt"] or 0) == 0:
                v.done += 1
                n += 1
            if r["status"] == "ok":
                v.ok += 1
                v.consec = 0
                v.window.append((False, None))
                continue
            v.err += 1
            v.consec += 1
            http = r["http_status"] if r["http_status"] is not None else r["ev_http"]
            text = " ".join(str(x) for x in (r["error"], r["ev_text"], r["ws_close_reason"]) if x)
            cls = classify_error(r["status"], http, text)
            v.classes[cls] += 1
            v.window.append((True, cls))
            snip = self._snip(f"{r['status']}" + (f" HTTP {http}" if http else "")
                              + (f" ws {r['ws_close_code']}" if r["ws_close_code"] else "")
                              + (f": {r['error'] or r['ev_text']}" if (r["error"] or r["ev_text"])
                                 else ""))
            v.snippets[cls] = snip
            if not backfill:
                v.events.append((now, cls, snip))
        if backfill:
            self.backfilled = n
            for v in self.vendors.values():     # recent history only: the vendor's window
                for is_err, cls in v.window:
                    if is_err and cls in ("auth", "payment", "rate_limit"):
                        v.events.append((now, cls, v.snippets.get(cls, "")))
        elif n:
            self.arrivals.append((now, n))
        if n or backfill:
            self.last_progress_t = now if n or backfill else self.last_progress_t
        while self.arrivals and now - self.arrivals[0][0] > self.th.eta_min * 60:
            self.arrivals.popleft()

    def _ingest_lag(self, conn) -> None:
        if "system_metrics" not in _tables(conn):
            return
        rows = conn.execute("SELECT rowid AS rid, loop_lag_max_ms FROM system_metrics "
                            "WHERE run_id=? AND rowid>? ORDER BY rowid",
                            (self.run_id, self.last_lag_rowid)).fetchall()
        if rows:
            self.last_lag_rowid = rows[-1]["rid"]
            vals = [r["loop_lag_max_ms"] for r in rows if r["loop_lag_max_ms"] is not None]
            self.lag_recent = vals[-600:]
            if vals:
                self.lag_max = max(self.lag_max, max(vals))
        else:
            self.lag_recent = []

    # .................................................................. judge
    @property
    def judge_path(self) -> Path:
        return self.db.parent / f"judge-status-{self.run_id}.json"

    def _read_judge(self, now: float, baseline: bool = False) -> None:
        """Read judge-status-<run_id>.json (written by `asr-bench score --judge`)."""
        try:
            d = json.loads(self.judge_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = None
        if self.score_procs is not None and not self.once:
            self.score_pids = self.score_procs(self.run_id)
            if self.score_pids:
                self.score_seen = True
        if not isinstance(d, dict):
            return
        key = str(d.get("started_utc") or d.get("score_id") or "?")
        if baseline and d.get("state") in ("done", "failed"):
            self.judge_baseline = key           # an earlier pass: counted, not followed
        if key != self.judge_pass:              # a new scoring pass
            self.judge_pass = key
            self.judge_err_prev = {}
            self.judge_batch_failed_prev = 0
            if key != self.judge_baseline:
                self.score_seen = bool(self.score_pids)
        self.judge = d
        if isinstance(d.get("usd"), (int, float)):
            self.judge_usd[key] = float(d["usd"])
        if isinstance(d.get("cap_usd"), (int, float)):
            self.judge_caps[key] = float(d["cap_usd"])
        if key == self.judge_baseline:
            self.judge_err_prev = dict(d.get("errors") or {})
            return
        errs = d.get("errors") or {}
        for msg, n in errs.items():
            delta = int(n) - int(self.judge_err_prev.get(msg, 0))
            if delta > 0:
                cls = classify_judge_error(msg)
                self.judge_err_classes[cls] += delta
                for _ in range(min(delta, 50)):
                    self.judge_events.append((now, cls, self._snip(msg)))
        self.judge_err_prev = {k: int(v) for k, v in errs.items()}
        bf = int(d.get("batch_items_failed") or 0)
        if bf > self.judge_batch_failed_prev:
            self.judge_events.append((now, "batch", f"{bf - self.judge_batch_failed_prev} batch "
                                      "requests ended errored/expired/canceled"))
        self.judge_batch_failed_prev = bf

    @property
    def judge_total(self) -> float:
        return sum(self.judge_usd.values())

    @property
    def combined_total(self) -> float:
        return self.total_cost + self.judge_total + self.gate_usd

    def _judge_active(self) -> bool:
        return (self.judge is not None and self.judge_pass != self.judge_baseline)

    def _judge_done(self, now: float) -> str | None:
        """The final judge message once the followed scoring pass ends (or never starts)."""
        if self._judge_active() and self.judge.get("state") == "done":
            return self._header("JUDGE FINISHED") + "\n" + self.status_text(now, final=True)
        if (not self._judge_active() and not self.score_pids and self.run_done_t is not None
                and now - self.run_done_t >= self.th.score_wait_h * 3600):
            return (self._header("NOTE") + f"\n- no scoring/judge pass started within "
                    f"{self.th.score_wait_h:g} h of the run finishing; watcher exits\n"
                    + self._total_line())
        return None

    def _judge_lines(self) -> list[str]:
        lines = []
        if self.judge is not None:
            d = self.judge
            key = self.judge_pass
            cap = self.judge_caps.get(key)
            usd = self.judge_usd.get(key, 0.0)
            capt = f" of cap ${cap:g} ({usd / cap:.0%})" if cap else ""
            old = " (earlier pass, finished before the run ended)" if key == self.judge_baseline \
                else ""
            lines.append(f"judge{old}: {d.get('state')}, score_id {d.get('score_id')}, model "
                         f"{d.get('model')}; spend ${usd:.2f}{capt}")
            lines.append(f"judge items: {d.get('judged', 0)} judged / {d.get('planned')} planned "
                         f"({d.get('exact_skipped', 0)} exact, free; {d.get('already_done', 0)} "
                         f"already done); {d.get('failed', 0)} failed, {d.get('skipped_cap', 0)} "
                         f"skipped at cap; batches {d.get('batches_ended', 0)}/"
                         f"{d.get('batches_sent', 0)} ended, {d.get('batch_items_failed', 0)} "
                         "batch requests failed")
            if self.judge_err_classes:
                lines.append(f"judge errors: {_fmt_counter(self.judge_err_classes)}")
            if self.score_procs is not None and not self.once and self._judge_active() \
                    and d.get("state") in ("preflight", "judging"):
                lines.append(f"score process alive (pid {', '.join(map(str, self.score_pids))})"
                             if self.score_pids else "score process NOT FOUND")
        elif self.run_done_sent and self.follow_judge:
            lines.append("judge: not started yet (waiting for `asr-bench score "
                         f"{self.run_id} --judge`)")
        return lines

    def _total_line(self) -> str:
        t = self.combined_total
        b = self.th.budget_usd
        pct = f" ({t / b:.0%})" if b else ""
        return (f"total spend ${t:.2f} of budget ${b:g}{pct} = vendors ${self.total_cost:.2f} "
                f"+ judge ${self.judge_total:.2f} + judge gate ${self.gate_usd:.2f}")

    # .................................................................. alerts
    def active_alerts(self, now: float) -> dict[str, Alert]:
        th, out = self.th, {}

        def add(key, text, repeat=True):
            out[key] = Alert(key, text, repeat)

        running = self.status != "done"     # vendor/process/stall checks end with the run
        for v in sorted(self.vendors.values(), key=lambda x: x.name) if running else []:
            last = next((c for e, c in reversed(v.window) if e), None)
            if v.consec >= th.consecutive:
                add(f"consec:{v.name}", f"{v.name}: {v.consec} consecutive errors (latest "
                    f"{last}): {v.snippets.get(last, '')}")
            if len(v.window) >= th.window_min_n and v.rate() > th.error_rate:
                cls = Counter(c for e, c in v.window if e)
                add(f"rate:{v.name}", f"{v.name}: {v.rate():.0%} errors in its last "
                    f"{len(v.window)} sessions ({_fmt_counter(cls)})")
            for cls, label in (("auth", "auth error (401/403, bad key?)"),
                               ("payment", "payment/quota error (402, credit exhausted?)")):
                recent = [e for e in v.events if e[1] == cls and now - e[0] <= th.event_min * 60]
                if recent:
                    add(f"{cls}:{v.name}", f"{v.name}: {label} x{len(recent)} in the last "
                        f"{th.event_min:g} min: {recent[-1][2]}")
            r429 = [e for e in v.events if e[1] == "rate_limit" and now - e[0] <= th.burst_min * 60]
            if len(r429) >= th.burst_429:
                add(f"429:{v.name}", f"{v.name}: {len(r429)} rate-limit (429) errors in the last "
                    f"{th.burst_min:g} min: {r429[-1][2]}")
            if v.projected and v.expected and v.done and v.cost >= th.vendor_over_min_usd:
                share = v.projected * min(1.0, v.done / v.expected)
                if share > 0 and v.cost > (1 + th.vendor_over) * share:
                    add(f"vcost:{v.name}", f"{v.name}: cost ${v.cost:.2f} is "
                        f"{v.cost / share - 1:.0%} over its projection so far (${share:.2f}; full "
                        f"projection ${v.projected:.2f})")
        if self.max_usd > 0:
            for step in th.cost_steps:
                if self.total_cost >= step * self.max_usd:
                    add(f"cost:{step:g}", f"total cost ${self.total_cost:.2f} passed {step:.0%} of "
                        f"max_usd ${self.max_usd:g} (the run stops scheduling above max_usd)",
                        repeat=False)
        if self.procs is not None and not self.once and not self.pids and running:
            if self.proc_seen:
                add("proc", "run process exited but the run is not finished (status "
                    f"{self.status!r}): crashed or killed?")
            else:
                add("proc", f"no `asr-bench run` process found for {self.run_name} and the run is "
                    f"not finished (status {self.status!r})")
        if (running and self.last_progress_t is not None
                and now - self.last_progress_t >= th.stall_min * 60):
            add("stall", f"no new sessions for {(now - self.last_progress_t) / 60:.0f} min")
        if self.disk_gb is not None and self.disk_gb < th.disk_gb:
            add("disk", f"disk free {self.disk_gb:.2f} GB (< {th.disk_gb:g} GB)")
        if running and self.lag_recent and statistics.median(self.lag_recent) > th.lag_ms:
            add("lag", f"event-loop lag median {statistics.median(self.lag_recent):.0f} ms over the "
                f"last poll (> {th.lag_ms:g} ms): latency numbers are suspect")
        if th.budget_usd > 0:
            for step in th.budget_steps:
                if self.combined_total >= step * th.budget_usd:
                    add(f"budget:{step:g}", f"combined spend passed {step:.0%} of the overall "
                        f"budget: {self._total_line()}", repeat=False)
        self._judge_alerts(now, add)
        return out

    def _judge_alerts(self, now: float, add) -> None:
        th, d, key = self.th, self.judge, self.judge_pass
        if d is None or not self._judge_active():
            return
        cap, usd = self.judge_caps.get(key), self.judge_usd.get(key, 0.0)
        if cap:
            for step in th.judge_steps:
                if usd >= step * cap:
                    add(f"jcost:{key}:{step:g}", f"judge spend ${usd:.2f} passed {step:.0%} of its "
                        f"cap ${cap:g} (--judge-max-usd; judging stops launching items at the cap)",
                        repeat=False)
        labels = {"payment": "judge credit/billing error (Anthropic credit balance too low?)",
                  "auth": "judge auth error (401/403, ANTHROPIC_API_KEY?)",
                  "batch": "judge batch requests errored/expired/canceled",
                  "rate_limit": "judge rate-limit (429) errors",
                  "overloaded": "judge overloaded/5xx errors",
                  "invalid_json": "judge replies unparsable (invalid JSON after retries)",
                  "timeout": "judge timeouts", "other": "judge errors"}
        for cls, label in labels.items():
            recent = [e for e in self.judge_events if e[1] == cls and now - e[0] <= th.event_min * 60]
            need = 1 if cls in ("payment", "auth", "batch") else th.judge_err_n
            if len(recent) >= need:
                add(f"judge_{cls}", f"{label}: {len(recent)} in the last {th.event_min:g} min: "
                    f"{recent[-1][2]}")
        state = d.get("state")
        if state == "failed":
            add(f"jfail:{key}", "scoring/judge pass FAILED without a score: "
                + self._snip(d.get("error")), repeat=False)
        elif (state in ("preflight", "judging") and self.score_procs is not None
              and not self.once and not self.score_pids):
            if self.score_seen:
                add("score_proc", f"score process exited without finishing (judge state {state!r}, "
                    f"score_id not completed): crashed or killed?")
            else:
                add("score_proc", f"no `asr-bench score {self.run_id}` process found but the judge "
                    f"status says {state!r}")

    def _alerts(self, now: float) -> str | None:
        active = self.active_alerts(now)
        new, again, cleared = [], [], []
        for k, a in active.items():
            self.titles[k] = a.text.split(":")[0] + ": " + _TITLES.get(k.split(":")[0], k)
            last = self.sent.get(k)
            if last is None:
                new.append(a.text)
                self.sent[k] = now
            elif a.repeat and now - last >= self.th.realert_min * 60:
                again.append(a.text)
                self.sent[k] = now
        for k in list(self.sent):
            if k not in active:
                cleared.append(self.titles.get(k, k))
                del self.sent[k]
        if not (new or again or cleared):
            return None
        parts = [self._header("ALERT" if new or again else "CLEARED")]
        parts += [f"- {t}" for t in new]
        parts += [f"- still: {t}" for t in again]
        if cleared:
            if new or again:
                parts.append("cleared:")
            parts += [f"- ok again: {t}" for t in cleared]
        parts.append(self._one_line(now))
        return "\n".join(parts)

    # .................................................................. text
    def _header(self, kind: str) -> str:
        return f"[asr-bench {self.run_name or self.name or ''}] {kind} {self.run_id or ''}".rstrip()

    def _eta(self, now: float) -> str:
        exp = self.expected
        if not exp:
            return ""
        done = sum(v.done for v in self.vendors.values() if not v.name.startswith("control:"))
        rem = max(0, exp - done)
        n = sum(k for _, k in self.arrivals)
        if rem == 0 or not self.arrivals or n == 0:
            return ""
        span = max(now - self.arrivals[0][0], 60.0)
        secs = rem / (n / span)
        return f", ETA ~{_dur(secs)} at the pace of the last {span / 60:.0f} min"

    def _one_line(self, now: float) -> str:
        done = sum(v.done for v in self.vendors.values())
        exp = self.expected
        prog = f"{done}/{exp} sessions" if exp else f"{done} sessions"
        cap = f" of max ${self.max_usd:g}" if self.max_usd else ""
        return f"({prog}; cost ${self.total_cost:.2f}{cap}{self._eta(now)})"

    def status_text(self, now: float, final: bool = False) -> str:
        lines = []
        done = sum(v.done for v in self.vendors.values() if not v.name.startswith("control:"))
        exp = self.expected
        if exp:
            lines.append(f"progress {done}/{exp} sessions ({done / exp:.1%}){self._eta(now)}")
        else:
            lines.append(f"progress {done} sessions")
        cost = f"cost ${self.total_cost:.2f}"
        if self.max_usd:
            cost += f" of max_usd ${self.max_usd:g} ({self.total_cost / self.max_usd:.0%})"
        if self.projected is not None:
            cost += f"; projected ${self.projected:.2f}"
        lines.append(cost)
        if not final:
            bits = []
            if self.procs is not None and not self.once:
                bits.append(f"process alive (pid {', '.join(map(str, self.pids))})" if self.pids
                            else "process NOT FOUND")
            if self.disk_gb is not None:
                bits.append(f"disk free {self.disk_gb:.1f} GB")
            if self.lag_recent:
                bits.append(f"loop lag median {statistics.median(self.lag_recent):.1f} ms "
                            f"(max {self.lag_max:.0f} ms)")
            if bits:
                lines.append("; ".join(bits))
        else:
            val = self.validity or {}
            el = f" after {_dur(now - self.started_t)} watched" if self.started_t else ""
            lines.append(f"run status done{el}; valid={val.get('valid')}"
                         + ("; STOPPED at max_usd (budget_stop)" if val.get("budget_stop") else "")
                         + (f"; runner spent_usd ${val['spent_usd']:.2f}"
                            if isinstance(val.get("spent_usd"), (int, float)) else ""))
        lines += self._judge_lines()
        lines.append(self._total_line())
        if self.plan_note:
            lines.append(self.plan_note)
        lines.append("vendors (ok / errors / recent error rate / cost / progress):")
        for v in sorted(self.vendors.values(), key=lambda x: x.name):
            prog = f"{v.done}/{v.expected}" if v.expected else f"{v.done}"
            proj = f" (proj ${v.projected:.2f})" if v.projected is not None else ""
            lines.append(f"- {v.name}: {v.ok} ok / {v.err} err / {v.rate():.0%} / "
                         f"${v.cost:.2f}{proj} / {prog}")
        errs = [v for v in sorted(self.vendors.values(), key=lambda x: x.name) if v.classes]
        if errs:
            lines.append("errors by class:")
            for v in errs:
                cls = max(v.classes, key=v.classes.get)
                lines.append(f"- {v.name}: {_fmt_counter(v.classes)}; e.g. {v.snippets.get(cls, '')}")
        return "\n".join(lines)


_TITLES = {"consec": "consecutive errors", "rate": "error rate", "auth": "auth errors",
           "payment": "payment/quota errors", "429": "rate-limit burst",
           "vcost": "cost over projection", "proc": "run process", "stall": "progress",
           "disk": "disk space", "lag": "event-loop lag", "cost": "cost threshold",
           "budget": "overall budget", "jcost": "judge cost threshold",
           "jfail": "judge pass failed", "score_proc": "score process",
           "judge_payment": "judge credit errors", "judge_auth": "judge auth errors",
           "judge_batch": "judge batch failures", "judge_rate_limit": "judge rate limits",
           "judge_overloaded": "judge overload errors", "judge_invalid_json": "judge invalid JSON",
           "judge_timeout": "judge timeouts", "judge_other": "judge errors"}


def _fmt_counter(c: Counter) -> str:
    return ", ".join(f"{k} x{n}" for k, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def _dur(secs: float) -> str:
    secs = max(0, int(secs))
    h, m = divmod(secs // 60, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m"


# ------------------------------------------------------------------ loop
def watch_loop(w: Watcher, notifier: Notifier, poll_s: float = 60.0,
               exit_on_finish: bool = True, sleep=time.sleep, max_polls: int | None = None) -> None:
    """Poll forever (until the followed run finishes). Never raises on a bad poll."""
    polls = 0
    notifier.log(f"watch started: db={w.db} name={w.name} run_id={w.want_run_id} poll={poll_s}s "
                 f"telegram={'on' if notifier.telegram else 'off'}")
    while True:
        try:
            msgs = w.poll()
        except Exception as e:          # a watcher bug must not kill the watcher silently
            msgs = []
            notifier.log(f"watch: poll error {type(e).__name__}: {scrub(str(e), 300)}")
        for n in w.notes:
            notifier.log(n)
        w.notes.clear()
        for m in msgs:
            notifier.send(m)
        polls += 1
        if (w.finished and exit_on_finish) or (max_polls and polls >= max_polls):
            return
        sleep(poll_s)
