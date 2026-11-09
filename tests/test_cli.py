# tests/test_cli.py
import json, logging, time
import numpy as np
from vibes import parse_argv

def test_argv_rule():
    assert parse_argv(["late", "drive", "home"]) == ("vibe", "late drive home")
    assert parse_argv(["library", "refresh"]) == ("library", "refresh")
    assert parse_argv(["vibe", "library", "refresh"]) == ("vibe", "library refresh")
    assert parse_argv(["inbox"]) == ("inbox", "")
    assert parse_argv(["eval", "--pilot"]) == ("eval", "--pilot")
    assert parse_argv([]) == ("usage", "") and parse_argv(["vibe"]) == ("usage", "")
    assert parse_argv(["descriptions", "off"]) == ("descriptions", "off")

class E:
    def __call__(self, texts): return np.array([[1.0, (len(t) % 5) / 5] for t in texts], dtype=np.float32)

def _library(tmp_path, n=30):
    from models import FakeSpotify, Track
    from library import refresh
    sp = FakeSpotify()
    for i in range(n):
        t = Track(f"spotify:track:{i}", f"S{i}", [(f"a{i%6}", f"A{i%6}")], "al", 2020, 1, 1)
        sp.catalog[t.uri] = t; sp.liked.append((t, "2024-01-01T00:00:00Z"))
    refresh(sp, ig_dir=tmp_path); return sp

def test_drain_fails_the_request_as_model_busy_when_another_model_appears(tmp_data, tmp_path, capsys):
    from ledger import Ledger
    from library import load_library
    from llm import ModelBusy
    from pipeline import Services
    from vibes import drain
    class BusyLLM:
        def complete(self, system, user, **kw): raise ModelBusy(70608, 37.0)
    sp = _library(tmp_path)
    L = Ledger(); rid = L.enqueue("cli", "rainy sunday, slow coffee songs")
    rows = drain(L, [rid], Services(sp=sp, llm=BusyLLM(), embedder=E(), lib=load_library()), notify="print")
    assert rows[0]["status"] == "failed" and rows[0]["error_kind"] == "model_busy"
    assert "failed (model_busy)" in capsys.readouterr().err

def test_drain_logs_only_exception_type_and_status_and_classifies_401(tmp_data, tmp_path, caplog, capsys):
    from ledger import Ledger
    from library import load_library
    from pipeline import Services
    from vibes import drain
    class Unauthorized(Exception):
        http_status = 401
    class RaisingLLM:
        def complete(self, system, user, **kw): raise Unauthorized(f"token expired while handling: {user}")
    sp = _library(tmp_path)
    L = Ledger(); rid = L.enqueue("cli", "songs for Priya's secret birthday")
    svc = Services(sp=sp, llm=RaisingLLM(), embedder=E(), lib=load_library())
    with caplog.at_level(logging.INFO, logger="vibes"):
        rows = drain(L, [rid], svc, notify="print")
    assert rows[0]["status"] == "failed" and rows[0]["error_kind"] == "spotify_auth"
    recs = [r for r in caplog.records if "failed" in r.getMessage()]
    assert recs and all(r.exc_info is None for r in recs)
    for r in recs:
        msg = r.getMessage()
        assert "Unauthorized" in msg and "401" in msg
        for word in ("Priya", "secret", "birthday", "token expired"): assert word not in msg
    assert "failed (spotify_auth)" in capsys.readouterr().err

def test_drain_classifies_a_spotify_rate_limit_and_says_so(tmp_data, tmp_path, capsys):
    from ledger import Ledger
    from library import load_library
    from pipeline import Services
    from vibes import drain
    from spotify_client import SpotifyLimited
    class LimitedLLM:
        def complete(self, system, user, **kw): raise SpotifyLimited(38858)
    sp = _library(tmp_path)
    L = Ledger(); rid = L.enqueue("cli", "rainy sunday, slow coffee songs")
    rows = drain(L, [rid], Services(sp=sp, llm=LimitedLLM(), embedder=E(), lib=load_library()), notify="print")
    assert rows[0]["status"] == "failed" and rows[0]["error_kind"] == "spotify_limited"
    assert "failed (spotify_limited)" in capsys.readouterr().err

def _inbox_env(monkeypatch):
    """cmd_inbox with no chat.db, no log files, no pushes, no model."""
    import inbox, push, vibes, llm
    sent = []
    monkeypatch.setattr(llm, "guard_reason", lambda: None)   # never run ps/vm_stat or look for the model in tests
    monkeypatch.setattr(inbox, "setup_logging", lambda: None)
    monkeypatch.setattr(inbox, "poll_and_queue", lambda L: [])
    monkeypatch.setattr(push, "send", lambda *a, **k: sent.append(a) or True)
    monkeypatch.setattr(vibes, "_services", lambda lib=None: (_ for _ in ()).throw(AssertionError("model must not load")))
    return sent

def test_inbox_skips_stale_recovery_while_a_live_lock_holder_exists(tmp_data, monkeypatch):
    import inbox, vibes
    from ledger import Ledger
    sent = _inbox_env(monkeypatch)
    L = Ledger(); rid = L.enqueue("imessage", "v", imessage_rowid=1); L.claim(rid)
    L.conn.execute("UPDATE requests SET started_at=? WHERE id=?", (time.time() - 3600, rid)); L.conn.commit()
    holder = inbox.Lock(); assert holder.acquire()            # another pass (our own live pid) is mid-drain
    assert vibes.cmd_inbox() == 0
    assert L.get(rid)["status"] == "running" and sent == []
    holder.release()
    assert vibes.cmd_inbox() == 0
    assert L.get(rid)["status"] == "failed" and L.get(rid)["error_kind"] == "timeout"
    assert sent == [("vibe failed", "timeout", {})]

def test_inbox_heartbeat_once_per_hour(tmp_data, monkeypatch, caplog):
    import vibes
    _inbox_env(monkeypatch)
    with caplog.at_level(logging.INFO, logger="vibes"):
        vibes.cmd_inbox(); vibes.cmd_inbox()
    beats = [r.getMessage() for r in caplog.records if r.getMessage().startswith("heartbeat")]
    assert beats == ["heartbeat queued=0"]

def test_inbox_rate_limit_drains_only_what_the_hour_allows(tmp_data, monkeypatch):
    import inbox, vibes
    from ledger import Ledger
    sent = _inbox_env(monkeypatch)
    L = Ledger()
    for i in range(8): L.claim(L.enqueue("imessage", "old", imessage_rowid=i))      # 8 started this hour
    fresh = [L.enqueue("imessage", "new", imessage_rowid=100 + i) for i in range(3)]
    monkeypatch.setattr(vibes, "drain", lambda L_, ids, svc, notify, lock=None: [])
    monkeypatch.setattr(vibes, "_services", lambda lib=None: type("S", (), {"lib": type("Lib", (), {"tracks": {"x": 1}})()})())
    assert vibes.cmd_inbox() == 0
    statuses = [L.get(r)["status"] for r in fresh]
    assert statuses == ["queued", "queued", "failed"] and L.get(fresh[2])["error_kind"] == "rate_limited"
    assert sent == [("vibe failed", "rate_limited", {})]
