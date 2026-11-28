"""asr-bench watch: alerts, de-duplication, judge tracking and scrubbing on a synthetic DB."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from asr_bench import watch as W
from asr_bench.storage import connect

RUN = "20261125T100000Z-abc123"
T0 = 1_800_000_000.0
MIN = 60.0


class FakeDB:
    """A results DB shaped like the runner's (storage.SCHEMA), written by the test."""

    def __init__(self, path: Path, max_usd: float = 10.0, name: str = "eu-full"):
        self.path = path
        self.conn = connect(path)
        self.n = 0
        self.rc = {"name": name, "max_usd": max_usd, "dataset": "data/x", "models": ["a", "b"]}
        self.set_status("running")
        for key in ("deepgram-nova3-eu", "gemini-live-transcribe"):
            self.conn.execute("INSERT INTO model_configs VALUES (?,?,?)",
                              (f"cid-{key}", key, json.dumps({"key": key})))
        self.conn.commit()

    def set_status(self, status: str, validity: dict | None = None):
        self.conn.execute("INSERT OR REPLACE INTO runs (run_id, created_utc, run_config, status, "
                          "validity) VALUES (?,?,?,?,?)",
                          (RUN, "2026-11-25T10:00:00+00:00", json.dumps(self.rc), status,
                           json.dumps(validity) if validity else None))
        self.conn.commit()

    def add(self, vendor: str, status: str = "ok", n: int = 1, cost: float = 0.01,
            error: str | None = None, http: int | None = None, phase: str = "sustain"):
        for _ in range(n):
            self.n += 1
            self.conn.execute(
                "INSERT INTO results (run_id, config_id, sample_id, condition, level, repeat, "
                "attempt, phase, status, error, http_status, text, cost_usd) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (RUN, f"cid-{vendor}", f"s{self.n}", "native", 1.0, 0, 0, phase, status, error,
                 http, "SECRET TRANSCRIPT TEXT", cost))
        self.conn.commit()


@pytest.fixture
def db(tmp_path):
    d = FakeDB(tmp_path / "eu.sqlite")
    yield d
    d.conn.close()


def make(db: FakeDB, **kw) -> W.Watcher:
    th = kw.pop("th", None) or W.Thresholds(budget_usd=kw.pop("budget_usd", 130.47))
    args = dict(name="eu-full", th=th, planner=None, procs=lambda name, cfg: [4242],
                disk=lambda p: 100.0, secrets=[], score_procs=lambda run_id: [],
                gate_dir=db.path.parent / "judge-gate")
    args.update(kw)
    return W.Watcher(db.path, **args)


def text(msgs):
    return "\n".join(msgs)


# ------------------------------------------------------------------ vendor alerts
def test_start_message_and_no_transcripts(db):
    db.add("deepgram-nova3-eu", n=3)
    w = make(db)
    msgs = w.poll(T0)
    assert len(msgs) == 1 and "START" in msgs[0] and RUN in msgs[0]
    assert "deepgram-nova3-eu: 3 ok / 0 err" in msgs[0]
    assert "TRANSCRIPT" not in text(msgs)


def test_error_streak_alert(db):
    w = make(db)
    w.poll(T0)
    db.add("deepgram-nova3-eu", n=10)
    db.add("gemini-live-transcribe", n=2)
    db.add("gemini-live-transcribe", status="timeout", error="no final within timeout of speech end",
           n=5)
    out = text(w.poll(T0 + MIN))
    assert "ALERT" in out
    assert "gemini-live-transcribe: 5 consecutive errors (latest timeout)" in out
    assert "deepgram-nova3-eu: " not in out.split("(")[0]      # healthy vendor not alerted
    assert "consec:deepgram-nova3-eu" not in w.sent


def test_payment_error_alerts_immediately(db):
    w = make(db)
    w.poll(T0)
    db.add("gemini-live-transcribe", n=30)
    db.add("gemini-live-transcribe", status="vendor_error", http=402,
           error="HTTP 402: Your prepaid credits are depleted. key=AIzaSyA1234567890abcdefghijklmnop")
    out = text(w.poll(T0 + MIN))
    assert "gemini-live-transcribe: payment/quota error" in out
    assert "AIza" not in out and "[redacted]" in out
    assert "payment:gemini-live-transcribe" in w.sent


def test_auth_and_429_burst(db):
    w = make(db)
    w.poll(T0)
    db.add("deepgram-nova3-eu", status="connect_error",
           error="InvalidStatus: server rejected WebSocket connection: HTTP 401")
    db.add("deepgram-nova3-eu", n=1)
    db.add("gemini-live-transcribe", status="vendor_error", http=429, error="Too Many Requests", n=3)
    db.add("gemini-live-transcribe", n=1)
    db.add("gemini-live-transcribe", status="vendor_error", http=429, error="Too Many Requests", n=2)
    out = text(w.poll(T0 + MIN))
    assert "deepgram-nova3-eu: auth error" in out
    assert "gemini-live-transcribe: 5 rate-limit (429) errors" in out


def test_error_rate_window(db):
    w = make(db)
    w.poll(T0)
    for _ in range(10):              # 2 errors in every 10 sessions: 20 %, never 5 in a row
        db.add("deepgram-nova3-eu", n=8)
        db.add("deepgram-nova3-eu", status="timeout", error="batch request timeout", n=2)
    out = text(w.poll(T0 + MIN))
    assert "deepgram-nova3-eu: 20% errors in its last 50 sessions (timeout x10)" in out


def test_dedup_realert_and_clear(db):
    w = make(db)
    w.poll(T0)
    db.add("gemini-live-transcribe", status="disconnected", error="ConnectionClosedError", n=6)
    assert "6 consecutive errors" in text(w.poll(T0 + MIN))
    db.add("gemini-live-transcribe", status="disconnected", error="ConnectionClosedError")
    assert w.poll(T0 + 2 * MIN) == []                      # same problem, within 30 min: quiet
    db.add("deepgram-nova3-eu")                            # progress, problem still on
    again = text(w.poll(T0 + 32 * MIN))
    assert "still: gemini-live-transcribe: 7 consecutive errors" in again
    db.add("gemini-live-transcribe", n=1)                  # an ok: streak over
    cleared = text(w.poll(T0 + 33 * MIN))
    assert "CLEARED" in cleared and "ok again: gemini-live-transcribe: consecutive errors" in cleared


def test_cost_thresholds_sent_once_each(db):
    w = make(db)                                           # max_usd 10
    w.poll(T0)
    db.add("deepgram-nova3-eu", cost=5.1)
    out = text(w.poll(T0 + MIN))
    assert "passed 50% of max_usd $10" in out and "80%" not in out
    db.add("deepgram-nova3-eu", cost=0.1)
    assert w.poll(T0 + 2 * MIN) == []
    db.add("gemini-live-transcribe", cost=3.0)
    out = text(w.poll(T0 + 40 * MIN))
    assert "passed 80% of max_usd" in out and "50%" not in out


def test_vendor_over_projection(db):
    w = make(db, planner=lambda rc: {"deepgram-nova3-eu": {"sessions": 100, "usd": 2.0},
                                     "gemini-live-transcribe": {"sessions": 100, "usd": 2.0}})
    w.poll(T0)
    db.add("deepgram-nova3-eu", n=20, cost=0.03)            # 0.60 vs 0.40 so far: +50 %
    db.add("gemini-live-transcribe", n=20, cost=0.02)
    out = text(w.poll(T0 + MIN))
    assert "deepgram-nova3-eu: cost $0.60 is 50% over its projection" in out
    assert "gemini-live-transcribe: cost" not in out
    assert "20/100" in w.status_text(T0 + MIN)


def test_process_stall_disk(db):
    pids = [[4242]]
    w = make(db, procs=lambda n, c: pids[0], disk=lambda p: 1.5)
    db.add("deepgram-nova3-eu")
    first = text(w.poll(T0))
    assert "disk free 1.50 GB (< 2 GB)" in first             # alerted on the first poll
    pids[0] = []
    out = text(w.poll(T0 + 16 * MIN))
    assert "run process exited but the run is not finished" in out
    assert "no new sessions for 16 min" in out
    assert "disk free 1.50 GB (<" not in out                  # not repeated within 30 min


def test_finished_summary(db):
    w = make(db, follow_judge=False)
    db.add("deepgram-nova3-eu", n=4)
    w.poll(T0)
    db.add("gemini-live-transcribe", status="vendor_error", http=503, error="Service Unavailable")
    db.set_status("done", {"valid": True, "budget_stop": False, "spent_usd": 0.05})
    out = text(w.poll(T0 + MIN))
    assert "FINISHED" in out and "valid=True" in out
    assert "gemini-live-transcribe: 5xx x1" in out
    assert w.finished


def test_finished_run_at_start_waits_for_new_run(db):
    db.set_status("done")
    w = make(db)
    assert w.poll(T0) == [] and w.run_id is None


# ------------------------------------------------------------------ judge
def judge_file(db: FakeDB, **d):
    base = {"run_id": RUN, "score_id": "sc1", "state": "judging", "cap_usd": 60.0, "usd": 0.0,
            "model": "claude-sonnet-5-5", "planned": 1000, "judged": 0, "failed": 0,
            "errors": {}, "started_utc": "2026-11-26T10:00:00+00:00"}
    base.update(d)
    (db.path.parent / f"judge-status-{RUN}.json").write_text(json.dumps(base), encoding="utf-8")


def done_run(db, **kw):
    w = make(db, **kw)
    db.add("deepgram-nova3-eu", n=2, cost=10.0)
    w.poll(T0)
    db.set_status("done", {"valid": True})
    out = text(w.poll(T0 + MIN))
    assert "FINISHED" in out and "following its scoring" in out and not w.finished
    return w


def test_judge_cost_thresholds(db):
    w = done_run(db, score_procs=lambda r: [999])
    judge_file(db, usd=31.0, judged=400)
    out = text(w.poll(T0 + 2 * MIN))
    assert "judge spend $31.00 passed 50% of its cap $60" in out and "80%" not in out
    judge_file(db, usd=49.0, judged=700)
    out = text(w.poll(T0 + 3 * MIN))
    assert "passed 80% of its cap" in out and "passed 50%" not in out
    assert "judge $49.00" in w._total_line()


def test_judge_credit_error_and_failed_pass(db):
    w = done_run(db)
    judge_file(db, state="failed", error="BadRequestError: Your credit balance is too low",
               errors={"BadRequestError: Your credit balance is too low to access the API": 1})
    out = text(w.poll(T0 + 2 * MIN))
    assert "judge credit/billing error" in out
    assert "scoring/judge pass FAILED without a score" in out


def test_judge_score_process_exit_and_finish(db):
    pids = [[999]]
    w = done_run(db, score_procs=lambda r: pids[0])
    judge_file(db, usd=5.0, judged=100)
    w.poll(T0 + 2 * MIN)
    pids[0] = []
    out = text(w.poll(T0 + 3 * MIN))
    assert "score process exited without finishing" in out
    judge_file(db, state="done", usd=20.0, judged=1000)
    out = text(w.poll(T0 + 4 * MIN))
    assert "JUDGE FINISHED" in out and w.finished
    assert "total spend $40.00 of budget $130.47" in out    # vendors 20 + judge 20


def test_combined_budget_alert_includes_gate(db, tmp_path):
    gate = db.path.parent / "judge-gate"
    gate.mkdir()
    (gate / "de.claude-sonnet-5-5.json").write_text(json.dumps(
        {"usd": 5.0, "utc": "2026-11-25T11:00:00+00:00"}), encoding="utf-8")
    (gate / "fr.old.json").write_text(json.dumps(       # before the run: not counted
        {"usd": 99.0, "utc": "2026-11-20T11:00:00+00:00"}), encoding="utf-8")
    w = make(db, budget_usd=30.0)
    w.poll(T0)
    db.add("deepgram-nova3-eu", cost=20.0)
    out = text(w.poll(T0 + MIN))
    assert "passed 80% of the overall budget" in out
    assert "judge gate $5.00" in out


# ------------------------------------------------------------------ helpers
@pytest.mark.parametrize("status,http,err,cls", [
    ("vendor_error", 402, "Payment Required", "payment"),
    ("vendor_error", 429, "insufficient_quota: check your billing", "payment"),
    ("vendor_error", 429, "Too Many Requests", "rate_limit"),
    ("connect_error", None, "InvalidStatus: server rejected WebSocket connection: HTTP 403", "auth"),
    ("vendor_error", 403, "SubscriptionDisabled: the trial subscription is disabled", "payment"),
    ("vendor_error", 502, "Bad Gateway", "5xx"),
    ("timeout", None, "no final within timeout of speech end", "timeout"),
    ("disconnected", None, "ConnectionClosedError: no close frame", "other"),
    ("no_final_stop", None, "live VAD never hit the labelled stop", "other"),
])
def test_classify_error(status, http, err, cls):
    assert W.classify_error(status, http, err) == cls


def test_classify_judge_error():
    assert W.classify_judge_error("Your credit balance is too low") == "payment"
    assert W.classify_judge_error("AuthenticationError: invalid x-api-key") == "auth"
    assert W.classify_judge_error("OverloadedError: Error code: 529 overloaded") == "overloaded"
    assert W.classify_judge_error("BatchItemFailed: batch request expired") == "batch"
    assert W.classify_judge_error("RuntimeError: judge reply unparsable after 3 attempts") == \
        "invalid_json"


def test_scrub():
    s = W.scrub("GET wss://api.x.com/v1/listen?token=abc123SECRET&model=nova HTTP 401 "
                "Authorization: Bearer sk-ant-api03-ABCDEFGHIJKLMNOP api_key=hunter2hunter2 "
                "x-goog-api-key: AIzaSyA1234567890abcdefghijklmnopq myverysecretvalue",
                limit=500, secrets=["myverysecretvalue"])
    for bad in ("abc123SECRET", "sk-ant", "hunter2", "AIza", "model=nova", "myverysecretvalue"):
        assert bad not in s, s
    assert "HTTP 401" in s and "wss://api.x.com/v1/listen" in s
    assert len(W.scrub("word " * 200, limit=50)) == 50


def test_process_matchers():
    names = {"eu-full.yaml"}
    assert W._is_run_cmd(["uv", "run", "asr-bench", "run", "configs/runs/eu-full.yaml", "--yes"],
                         names)
    assert W._is_run_cmd(["/srv/asr-bench/.venv/bin/python", "/srv/asr-bench/.venv/bin/asr-bench",
                          "run", "configs/runs/eu-full.yaml", "--yes"], names)
    assert not W._is_run_cmd(["uv", "run", "asr-bench", "watch", "--config",
                              "configs/runs/eu-full.yaml"], names)
    assert not W._is_run_cmd(["uv", "run", "asr-bench", "run", "configs/runs/eu-smoke.yaml"], names)
    assert W._is_score_cmd(["uv", "run", "asr-bench", "score", RUN, "--judge"], RUN)
    assert not W._is_score_cmd(["uv", "run", "asr-bench", "watch", "--run-id", RUN], RUN)


def test_open_ro_is_read_only(db):
    conn = W.open_ro(db.path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM runs")
    finally:
        conn.close()


def test_notifier_telegram_and_fallback(tmp_path):
    sent = []
    n = W.Notifier(tmp_path / "a.log", token="123:abc", chat_id="42", echo=lambda s: None,
                   post=lambda body: (sent.append(body) or (200, "ok")))
    assert n.send("hello") and sent[0]["chat_id"] == "42" and sent[0]["text"] == "hello"
    echoed = []
    m = W.Notifier(tmp_path / "b.log", token="", chat_id="", echo=echoed.append)
    m.send("one")
    m.send("two")
    assert sum("not set" in e for e in echoed) == 1          # warned once
    log = (tmp_path / "b.log").read_text(encoding="utf-8")
    assert "one" in log and "two" in log
    bad = W.Notifier(tmp_path / "c.log", token="123:SECRETTOKENVALUE", chat_id="42", echo=echoed.append,
                     post=lambda body: (401, "Unauthorized bot123:SECRETTOKENVALUE"))
    assert not bad.send("x")
    assert "SECRETTOKENVALUE" not in (tmp_path / "c.log").read_text(encoding="utf-8")


def test_watch_loop_exits_on_finish(db):
    w = make(db, follow_judge=False)
    db.add("deepgram-nova3-eu")
    db.set_status("done")
    w.ignore = set()                                           # explicit: follow it anyway
    got = []
    n = W.Notifier(db.path.parent / "w.log", dry_run=True, echo=got.append)
    W.watch_loop(w, n, poll_s=0, sleep=lambda s: None, max_polls=3)
    assert any("FINISHED" in g for g in got)


def test_judge_status_writer(tmp_path):
    from asr_bench.scoring import JudgeStatus

    class Ev:
        model = "m"

        def cost_usd(self):
            return 1.25
    st = JudgeStatus(tmp_path / "judge-status-r.json", "r", 60.0, Ev())
    st.note_error(RuntimeError("judge reply unparsable after 3 attempts"))
    st.update(force=True, state="judging", planned=10, judged=3)
    d = json.loads((tmp_path / "judge-status-r.json").read_text(encoding="utf-8"))
    assert d["usd"] == 1.25 and d["cap_usd"] == 60.0 and d["judged"] == 3 and d["state"] == "judging"
    assert list(d["errors"].values()) == [1]


def test_plan_expectation_counts_sessions_per_vendor(mini_dataset):
    rc = {"name": "t", "dataset": str(mini_dataset.resolve()), "models": ["mock-stream", "mock-batch"],
          "conditions": ["native", "tel8k"], "levels": [1, 8],
          "level_overrides": {8: {"conditions": ["tel8k"]}}}
    exp = W.plan_expectation(rc)
    n = sum(1 for _ in (mini_dataset / "manifest.jsonl").open(encoding="utf-8"))
    assert exp["mock-stream"]["sessions"] == 3 * n          # level 1: 2 conditions, level 8: 1
    assert exp["mock-batch"]["usd"] == 0.0


# ------------------------------------------------------------------ --new-only before the DB exists
def test_new_only_follows_run_that_creates_the_db(tmp_path):
    """2026-11-24 bug: the watcher started before the run, when results/eu.sqlite did not exist;
    its first successful read already contained the new run, which it then ignored as 'old'."""
    path = tmp_path / "eu.sqlite"
    th = W.Thresholds(budget_usd=130.47)
    w = W.Watcher(path, name="eu-full", th=th, planner=None, procs=lambda name, cfg: [4242],
                  disk=lambda p: 100.0, secrets=[], score_procs=lambda run_id: [],
                  gate_dir=tmp_path / "judge-gate", new_only=True)
    assert w.poll(T0) == []                      # no DB yet
    d = FakeDB(path)                             # the run creates the DB and its run row
    d.add("deepgram-nova3-eu", n=2)
    msgs = w.poll(T0 + MIN)
    d.conn.close()
    assert len(msgs) == 1 and "START" in msgs[0] and RUN in msgs[0]


def test_new_only_still_ignores_runs_present_at_start(db):
    db.add("deepgram-nova3-eu", n=2)
    w = make(db, new_only=True)
    assert w.poll(T0) == []                      # the existing run is not followed
