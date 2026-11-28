"""scripts/gladia_sessions.py against a fake Gladia API (no network)."""
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "gladia_sessions", Path(__file__).resolve().parents[1] / "scripts" / "gladia_sessions.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

NOW = datetime(2026, 11, 24, 12, 30, tzinfo=timezone.utc)


class Resp:
    def __init__(self, code, data=None):
        self.status_code, self._data = code, data or {}
        self.ok = code < 400

    def json(self):
        return self._data

    def raise_for_status(self):
        assert self.ok


class FakeGladia:
    def __init__(self, sessions, delete_code=200):
        self.sessions, self.delete_code, self.deleted = sessions, delete_code, []

    def get(self, url, params=None, headers=None, timeout=None):
        assert headers["x-gladia-key"] == "k"
        s = [x for x in self.sessions if not params.get("status") or x["status"] == params["status"]]
        return Resp(200, {"items": s})

    def delete(self, url, headers=None, timeout=None):
        self.deleted.append(url.rsplit("/", 1)[1])
        return Resp(self.delete_code)


def sessions():
    return [
        {"id": "old1", "status": "processing", "created_at": "2026-11-24T11:20:00.000Z"},
        {"id": "old2", "status": "processing", "created_at": "2026-11-24T11:28:50.206Z"},
        {"id": "live", "status": "processing", "created_at": "2026-11-24T12:28:00.000Z"},  # 2 min
        {"id": "done", "status": "done", "created_at": "2026-11-24T11:00:00.000Z"},
    ]


def test_dry_run_deletes_nothing():
    g = FakeGladia(sessions())
    out = []
    res = G.clear(g, "k", older_than_min=10, yes=False, now=NOW, out=out.append)
    assert g.deleted == [] and res == {"dry_run": 2}
    assert any("would delete old1" in l for l in out) and not any("live" in l for l in out)


def test_yes_deletes_only_old_processing():
    g = FakeGladia(sessions())
    res = G.clear(g, "k", older_than_min=10, yes=True, now=NOW, out=lambda *_: None)
    assert g.deleted == ["old1", "old2"] and res == {"deleted": 2}   # never "live" or "done"


def test_refused_delete_is_reported():
    g = FakeGladia(sessions(), delete_code=403)
    res = G.clear(g, "k", older_than_min=10, yes=True, now=NOW, out=lambda *_: None)
    assert res == {"http_403": 2}
