"""requests.sqlite: the queue and the record of every playlist built."""
from __future__ import annotations
import sqlite3, time, uuid
from paths import data_dir

ERROR_KINDS = {"spotify_auth", "spotify_limited", "model_missing", "model_busy", "no_library", "rate_limited", "timeout", "error"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS requests(
  id TEXT PRIMARY KEY, source TEXT, imessage_rowid INTEGER UNIQUE, vibe TEXT, created_at REAL,
  started_at REAL, finished_at REAL, attempts INT NOT NULL DEFAULT 0,
  status TEXT, error_kind TEXT, playlist_id TEXT, playlist_url TEXT, title TEXT,
  n_known INT, n_new INT, topped_up INT, fallback INT, excluded INT, genres_available INT,
  public_mismatch INT, k INT, model TEXT, prompt_hash TEXT, seconds REAL, cards TEXT);
CREATE TABLE IF NOT EXISTS request_tracks(request_id TEXT, position INT, uri TEXT, kind TEXT, why TEXT,
  PRIMARY KEY(request_id, position));
"""

def _add_cards_column(conn) -> None:
    """Ledgers made before 2026-11-02 lack `cards` (live-descriptions spec §6). Two processes may both try;
    the loser's duplicate-column error is harmless."""
    try:
        with conn: conn.execute("ALTER TABLE requests ADD COLUMN cards TEXT")
    except sqlite3.OperationalError as e:
        if "duplicate column" not in str(e): raise

class Ledger:
    def __init__(self, path=None):
        self.conn = sqlite3.connect(path or data_dir() / "requests.sqlite")
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        if "cards" not in {r[1] for r in self.conn.execute("PRAGMA table_info(requests)")}:
            _add_cards_column(self.conn)

    def enqueue(self, source, vibe, imessage_rowid=None) -> str | None:
        rid = uuid.uuid4().hex
        try:
            with self.conn:
                self.conn.execute("INSERT INTO requests(id,source,imessage_rowid,vibe,created_at,status) VALUES(?,?,?,?,?,'queued')",
                                  (rid, source, imessage_rowid, vibe, time.time()))
        except sqlite3.IntegrityError:
            return None
        return rid

    def get(self, rid): return dict(self.conn.execute("SELECT * FROM requests WHERE id=?", (rid,)).fetchone())
    def tracks(self, rid):
        return [tuple(r) for r in self.conn.execute("SELECT position,uri,kind,why FROM request_tracks WHERE request_id=? ORDER BY position", (rid,))]

    def claim(self, rid):
        """Atomic: only a queued row can become running; attempts counts every start."""
        with self.conn:
            cur = self.conn.execute("UPDATE requests SET status='running', attempts=attempts+1, started_at=? "
                                    "WHERE id=? AND status='queued'", (time.time(), rid))
            return self.get(rid) if cur.rowcount == 1 else None

    def claim_next(self, source=None):
        q = "SELECT id FROM requests WHERE status='queued'" + (" AND source=?" if source else "") + " ORDER BY created_at LIMIT 1"
        row = self.conn.execute(q, (source,) if source else ()).fetchone()
        return self.claim(row[0]) if row else None

    def finish(self, rid, *, status, tracks, **fields):
        fields["finished_at"] = time.time()
        if status == "done": fields["error_kind"] = None      # a row recovered then rebuilt must not keep 'timeout'
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.conn:
            self.conn.execute(f"UPDATE requests SET status=?, {cols} WHERE id=?", (status, *[int(v) if isinstance(v, bool) else v for v in fields.values()], rid))
            self.conn.executemany("INSERT OR REPLACE INTO request_tracks VALUES(?,?,?,?,?)", [(rid, *t) for t in tracks])

    def fail(self, rid, error_kind):
        if error_kind not in ERROR_KINDS: raise ValueError("error_kind must be one of the fixed enum")
        with self.conn:
            self.conn.execute("UPDATE requests SET status='failed', error_kind=?, finished_at=? WHERE id=?", (error_kind, time.time(), rid))

    def requeue(self, rid):
        with self.conn:
            self.conn.execute("UPDATE requests SET status='queued' WHERE id=?", (rid,))

    def bump_attempts(self, rid):
        """A model-guard refusal counts as an attempt without ever claiming the row."""
        with self.conn:
            self.conn.execute("UPDATE requests SET attempts=attempts+1 WHERE id=?", (rid,))

    def recover_stale(self, max_age_s=900) -> list[str]:
        """Rows left running by a dead pass become failed/timeout."""
        cutoff = time.time() - max_age_s
        ids = [r[0] for r in self.conn.execute("SELECT id FROM requests WHERE status='running' AND started_at<?", (cutoff,))]
        for rid in ids: self.fail(rid, "timeout")
        return ids

    def imessage_started_last_hour(self) -> int:
        return self.conn.execute("SELECT count(*) FROM requests WHERE source='imessage' AND started_at>?", (time.time() - 3600,)).fetchone()[0]

    def queued_ids(self, source=None):
        q = "SELECT id FROM requests WHERE status='queued'" + (" AND source=?" if source else "") + " ORDER BY created_at"
        return [r[0] for r in self.conn.execute(q, (source,) if source else ())]
