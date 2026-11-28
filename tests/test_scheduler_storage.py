import sqlite3

from asr_bench.load.scheduler import open_loop
from asr_bench.storage import Store, config_id


def test_open_loop_rate_and_phases():
    arr = open_loop(4000, level=8, mean_session_s=4.0, seed=3)
    rate = (len(arr) - 1) / (arr[-1].t_s - arr[0].t_s)
    assert abs(rate - 2.0) / 2.0 < 0.05          # lambda = 8 / 4 s
    assert arr[0].phase == "ramp" and arr[-1].phase == "cooldown"
    assert sum(a.phase == "sustain" for a in arr) > 3900


def test_open_loop_is_a_fixed_schedule():
    # offered load is decided before any response arrives [D21]
    assert [a.t_s for a in open_loop(50, 8, 4.0, 1)] == [a.t_s for a in open_loop(50, 8, 4.0, 1)]


def test_config_id_changes_with_any_param():
    a = {"key": "m", "params": {"chunk_ms": 80}}
    b = {"key": "m", "params": {"chunk_ms": 560}}
    assert config_id(a) != config_id(b) and config_id(a) == config_id(dict(a))


def test_writer_thread_counts(tmp_path):
    s = Store(tmp_path / "x.sqlite", batch=7)
    row = {"run_id": "r", "level": 1, "phase": "p", "cpu_pct": 0, "mem_mb": 0, "sockets": 0,
           "loop_lag_max_ms": 0, "active_streams": 0, "net_sent": 0, "net_recv": 0}
    for i in range(53):
        s.put("system_metrics", {**row, "t_ns": i})
    s.flush_sync()
    assert s.written("system_metrics") == 53
    s.close()
    n = sqlite3.connect(tmp_path / "x.sqlite").execute("select count(*) from system_metrics").fetchone()[0]
    assert n == 53
