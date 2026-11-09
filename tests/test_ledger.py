import time
from ledger import Ledger, ERROR_KINDS

def test_enqueue_claim_finish_roundtrip(tmp_data):
    L = Ledger()
    rid = L.enqueue("cli", "late drive")
    assert L.get(rid)["status"] == "queued"
    row = L.claim_next()
    assert row["id"] == rid and L.get(rid)["status"] == "running"
    L.finish(rid, status="done", playlist_id="p", playlist_url="u", title="T", n_known=16, n_new=3,
             topped_up=0, fallback=False, excluded=0, public_mismatch=False, model="m", prompt_hash="h", seconds=1.5,
             tracks=[(0, "spotify:track:a", "known", "w")])
    r = L.get(rid); assert r["status"] == "done" and r["n_new"] == 3
    assert L.tracks(rid) == [(0, "spotify:track:a", "known", "w")]
    assert L.claim_next() is None

def test_imessage_rowid_is_unique(tmp_data):
    L = Ledger()
    assert L.enqueue("imessage", "a", imessage_rowid=5) is not None
    assert L.enqueue("imessage", "a", imessage_rowid=5) is None

def test_rate_limit_counts_only_started_imessage_rows_in_last_hour(tmp_data):
    L = Ledger()
    ids = [L.enqueue("imessage", "v", imessage_rowid=i) for i in range(10)]
    assert L.imessage_started_last_hour() == 0
    for rid in ids: L.claim(rid)
    assert L.imessage_started_last_hour() == 10
    L.claim(L.enqueue("cli", "v"))
    assert L.imessage_started_last_hour() == 10

def test_fail_uses_enum_only(tmp_data):
    L = Ledger(); rid = L.enqueue("cli", "v"); L.claim_next()
    L.fail(rid, "spotify_auth"); assert L.get(rid)["error_kind"] == "spotify_auth"
    try: L.fail(rid, "stack trace text"); assert False
    except ValueError: pass

def test_claim_increments_attempts_and_requeue_keeps_count(tmp_data):
    L = Ledger(); rid = L.enqueue("cli", "v")
    row = L.claim_next(); assert row["attempts"] == 1 and row["started_at"] is not None
    L.requeue(rid); r = L.get(rid)
    assert r["status"] == "queued" and r["attempts"] == 1
    assert L.claim(rid)["attempts"] == 2
    assert L.claim(rid) is None            # not queued any more → atomic claim refuses

def test_bump_attempts_without_claim(tmp_data):
    L = Ledger(); rid = L.enqueue("imessage", "v", imessage_rowid=1)
    L.bump_attempts(rid); L.bump_attempts(rid)
    assert L.get(rid)["attempts"] == 2 and L.get(rid)["status"] == "queued"

def test_recover_stale_running_rows(tmp_data):
    L = Ledger(); rid = L.enqueue("cli", "v"); L.claim(rid)
    L.conn.execute("UPDATE requests SET started_at=? WHERE id=?", (time.time() - 3600, rid)); L.conn.commit()
    assert L.recover_stale(max_age_s=900) == [rid] and L.get(rid)["error_kind"] == "timeout"

def test_finish_done_clears_a_previous_error_kind(tmp_data):
    L = Ledger(); rid = L.enqueue("cli", "v"); L.claim(rid)
    L.conn.execute("UPDATE requests SET started_at=? WHERE id=?", (time.time() - 3600, rid)); L.conn.commit()
    assert L.recover_stale(max_age_s=900) == [rid]           # failed/timeout by a pass that assumed us dead
    L.finish(rid, status="done", playlist_id="p", playlist_url="u", title="T", n_known=1, n_new=0, tracks=[])
    r = L.get(rid); assert r["status"] == "done" and r["error_kind"] is None

OLD_REQUESTS = ("CREATE TABLE requests(id TEXT PRIMARY KEY, source TEXT, imessage_rowid INTEGER UNIQUE, vibe TEXT, "
                "created_at REAL, started_at REAL, finished_at REAL, attempts INT NOT NULL DEFAULT 0, status TEXT, "
                "error_kind TEXT, playlist_id TEXT, playlist_url TEXT, title TEXT, n_known INT, n_new INT, topped_up INT, "
                "fallback INT, excluded INT, genres_available INT, public_mismatch INT, k INT, model TEXT, "
                "prompt_hash TEXT, seconds REAL)")

def test_an_old_ledger_gains_the_cards_column(tmp_data):
    import sqlite3
    from ledger import Ledger
    old = sqlite3.connect(tmp_data / "requests.sqlite"); old.execute(OLD_REQUESTS); old.commit(); old.close()
    L = Ledger(); rid = L.enqueue("cli", "x")
    assert "cards" in L.get(rid) and L.get(rid)["cards"] is None
    assert Ledger().get(rid)["cards"] is None                     # opening again is fine

def test_adding_the_column_twice_is_harmless(tmp_data):
    import sqlite3
    from ledger import Ledger, _add_cards_column
    L = Ledger(); _add_cards_column(L.conn); _add_cards_column(L.conn)   # a second process's ALTER loses the race
