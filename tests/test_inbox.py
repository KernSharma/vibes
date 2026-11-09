# tests/test_inbox.py
import json, os, sqlite3, time
import pytest
import inbox
from inbox import match_vibe, scan_messages, Watermark, Lock, plist_text, plan_batch, open_chat_db

def test_match_vibe_regex():
    assert match_vibe("vibe: late drive") == "late drive"
    assert match_vibe("  Vibe - sad\nmulti") == "sad\nmulti"
    assert match_vibe("vibes are good") is None and match_vibe("no vibe: here") is None

def _chat(tmp_path, rows):
    db = tmp_path / "chat.db"; c = sqlite3.connect(db)
    c.executescript("CREATE TABLE message(ROWID INTEGER PRIMARY KEY, text TEXT, attributedBody BLOB, is_from_me INT, date INT, handle_id INT);")
    c.executemany("INSERT INTO message VALUES(?,?,?,?,?,?)", rows); c.commit(); c.close(); return db

def test_scan_only_from_me_and_after_watermark(tmp_path):
    db = _chat(tmp_path, [(1, "vibe: old", None, 1, 0, 0), (2, "vibe: theirs", None, 0, 0, 0), (3, "vibe: mine", None, 1, 0, 0), (4, "hi", None, 1, 0, 0)])
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out, max_rowid = scan_messages(conn, since_rowid=1)
    assert out == [(3, "mine")] and max_rowid == 4

def test_watermark_first_run_sets_without_acting_and_never_decreases(tmp_data):
    w = Watermark()
    assert w.get() is None
    w.set(10); assert w.get() == 10
    w.set(5); assert w.get() == 10

def test_lock_is_stale_only_when_pid_dead(tmp_data):
    l1 = Lock(); assert l1.acquire() is True
    l2 = Lock(); assert l2.acquire() is False            # live pid
    l1.release()
    (tmp_data / "vibes.lock").write_text("999999")        # dead pid
    assert Lock().acquire() is True

def test_plist_uses_venv_python_and_two_minutes():
    p = plist_text()
    assert "vibes.py</string>" in p and "<string>inbox</string>" in p and "<integer>120</integer>" in p
    assert "KeepAlive" not in p and "<key>RunAtLoad</key>\n\t<false/>" in p

def test_plist_user_falls_back_to_the_login_name_not_a_hardcoded_one(monkeypatch):
    monkeypatch.delenv("USER", raising=False); monkeypatch.setenv("LOGNAME", "someone")
    assert "<key>USER</key><string>someone</string>" in plist_text()

def test_plist_runs_texted_requests_unthrottled():
    # unset ProcessType = launchd's "light resource limits" (CPU + I/O); measured 2026-10-22: the same
    # pick-sized call took 328 s as such a job vs 264 s from a terminal
    assert "<key>ProcessType</key>\n\t<string>Interactive</string>" in plist_text()

def test_lock_holder_alive_tracks_the_pid_in_the_file(tmp_data):
    assert Lock().holder_alive() is False                   # no file
    l1 = Lock(); l1.acquire(); assert Lock().holder_alive() is True
    l1.release(); assert Lock().holder_alive() is False
    (tmp_data / "vibes.lock").write_text("999999"); assert Lock().holder_alive() is False
    (tmp_data / "vibes.lock").write_text("garbage"); assert Lock().holder_alive() is False

def test_lock_treats_unparseable_or_zero_pid_as_stale(tmp_data):
    for junk in ("", "0", "garbage"):
        (tmp_data / "vibes.lock").write_text(junk)
        l = Lock(); assert l.acquire() is True, junk; l.release()

def test_plan_batch_respects_pass_and_hour_caps():
    q = ["a", "b", "c"]
    assert plan_batch(q, started_last_hour=8) == (["a", "b"], ["c"])          # 2 left this hour
    assert plan_batch(q, started_last_hour=10) == ([], ["a", "b", "c"])        # hour exhausted
    assert plan_batch(q, started_last_hour=12) == ([], ["a", "b", "c"])        # never negative
    assert plan_batch(["a", "b", "c", "d", "e"], 0) == (["a", "b", "c"], ["d", "e"])
    assert plan_batch([], 0) == ([], [])

def test_open_chat_db_unopenable_path_returns_none(tmp_data, tmp_path, monkeypatch):
    d = tmp_path / "notadb"; d.mkdir()
    monkeypatch.setattr(inbox, "CHAT_DB", d)                 # a directory: sqlite cannot open it
    assert open_chat_db() == (None, None)
    f = tmp_path / "junk.db"; f.write_bytes(b"not sqlite at all" * 100)
    monkeypatch.setattr(inbox, "CHAT_DB", f)                 # opens, but 'file is not a database' → no snapshot
    assert open_chat_db() == (None, None)
    assert not (tmp_data / "tmp" / "chat-snapshot.db").exists()

def test_open_chat_db_snapshot_copy_failure_is_logged_not_raised(tmp_data, tmp_path, monkeypatch, caplog):
    f = tmp_path / "chat.db"; f.write_bytes(b"x")
    monkeypatch.setattr(inbox, "CHAT_DB", f)
    class FakeSqlite:
        DatabaseError = sqlite3.DatabaseError
        @staticmethod
        def connect(*a, **k): raise sqlite3.OperationalError("attempt to write a readonly database")
    monkeypatch.setattr(inbox, "sqlite3", FakeSqlite)
    def boom(*a, **k): raise OSError("copy denied")
    monkeypatch.setattr(inbox.shutil, "copy2", boom)
    with caplog.at_level("WARNING", logger="vibes"):
        assert open_chat_db() == (None, None)
    assert any("snapshot copy failed" in r.getMessage() for r in caplog.records)
    assert open_chat_db() == (None, None)                     # second call inside the hour: no retry, no exception


def test_rotate_launchd_logs_caps_stdout_stderr(tmp_path, monkeypatch):
    import inbox
    monkeypatch.setattr(inbox, "LOG_DIR", tmp_path)
    big = tmp_path / "inbox.err.log"; big.write_bytes(b"x" * 2000)
    small = tmp_path / "inbox.out.log"; small.write_bytes(b"y" * 10)
    inbox.rotate_launchd_logs(max_bytes=1000)
    assert not big.exists() and (tmp_path / "inbox.err.log.1").read_bytes() == b"x" * 2000
    assert small.read_bytes() == b"y" * 10
    # a second rotation overwrites the single backup
    big.write_bytes(b"z" * 2000); inbox.rotate_launchd_logs(max_bytes=1000)
    assert (tmp_path / "inbox.err.log.1").read_bytes() == b"z" * 2000
