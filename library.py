"""Index the owner's Spotify library into data/library.sqlite and load it into memory."""
from __future__ import annotations
import csv, json, pathlib, sqlite3
from dataclasses import dataclass, field
from models import Spotify, Track
from paths import data_dir, IG_DIR

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks(uri TEXT PRIMARY KEY, name TEXT, artists_json TEXT, album TEXT,
  year INT, popularity INT, duration_ms INT, liked_at TEXT);
CREATE TABLE IF NOT EXISTS playlists(id TEXT PRIMARY KEY, name TEXT, description TEXT, snapshot_id TEXT, kind TEXT);
CREATE TABLE IF NOT EXISTS membership(playlist_id TEXT, uri TEXT, added_at TEXT, PRIMARY KEY(playlist_id, uri));
CREATE TABLE IF NOT EXISTS artist_genres(artist_id TEXT PRIMARY KEY, name TEXT, genres_json TEXT);
CREATE TABLE IF NOT EXISTS ig(uri TEXT PRIMARY KEY, caption TEXT, posted_at INT);
CREATE TABLE IF NOT EXISTS cards(uri TEXT PRIMARY KEY, schema_version INT, text TEXT, embedding BLOB);
"""

def open_db() -> sqlite3.Connection:
    conn = sqlite3.connect(data_dir() / "library.sqlite")
    conn.executescript(SCHEMA)
    return conn

def kind_of(name: str) -> str:
    return "vibe" if name.strip().lower().startswith("vibe:") else "user"

def _upsert_track(conn, t: Track):
    conn.execute("INSERT INTO tracks(uri,name,artists_json,album,year,popularity,duration_ms) VALUES(?,?,?,?,?,?,?) "
                 "ON CONFLICT(uri) DO UPDATE SET name=excluded.name, artists_json=excluded.artists_json, "
                 "album=excluded.album, year=excluded.year, popularity=excluded.popularity, duration_ms=excluded.duration_ms",
                 (t.uri, t.name, json.dumps(t.artists), t.album, t.year, t.popularity, t.duration_ms))

def refresh(sp: Spotify, ig_dir: pathlib.Path = IG_DIR) -> dict:
    conn = open_db()
    with conn:
        conn.execute("UPDATE tracks SET liked_at=NULL")
        for t, added in sp.saved_tracks():
            _upsert_track(conn, t)
            conn.execute("UPDATE tracks SET liked_at=? WHERE uri=?", (added, t.uri))
        seen = set()
        for p in sp.owned_playlists():
            seen.add(p.id)
            row = conn.execute("SELECT snapshot_id FROM playlists WHERE id=?", (p.id,)).fetchone()
            conn.execute("INSERT OR REPLACE INTO playlists VALUES(?,?,?,?,?)",
                         (p.id, p.name, p.description, p.snapshot_id, kind_of(p.name)))
            have = conn.execute("SELECT COUNT(*) FROM membership WHERE playlist_id=?", (p.id,)).fetchone()[0]
            if row and row[0] == p.snapshot_id and have > 0:      # an empty cache is never trusted
                continue
            conn.execute("DELETE FROM membership WHERE playlist_id=?", (p.id,))
            for t, added in sp.playlist_items(p.id):
                _upsert_track(conn, t)
                conn.execute("INSERT OR IGNORE INTO membership VALUES(?,?,?)", (p.id, t.uri, added))
        for (pid,) in conn.execute("SELECT id FROM playlists").fetchall():
            if pid not in seen:
                conn.execute("DELETE FROM membership WHERE playlist_id=?", (pid,))
                conn.execute("DELETE FROM playlists WHERE id=?", (pid,))
        known = {r[0] for r in conn.execute("SELECT artist_id FROM artist_genres")}
        ids = set()
        for (aj,) in conn.execute("SELECT artists_json FROM tracks"):
            ids.update(aid for aid, _ in json.loads(aj) if aid)
        missing = sorted(ids - known)
        for a in sp.artists(missing):
            conn.execute("INSERT OR REPLACE INTO artist_genres VALUES(?,?,?)", (a.id, a.name, json.dumps(a.genres)))
        conn.execute("DELETE FROM ig")
        posts = ig_dir / "posts.json"; matches = ig_dir / "matches.csv"
        if posts.exists() and matches.exists():
            by_code = {p["code"]: p for p in json.loads(posts.read_text())}
            with open(matches, newline="") as fh:
                for r in csv.DictReader(fh):
                    p = by_code.get(r["code"])
                    if p and r.get("uri"):
                        cap = ((p.get("caption") or {}).get("text") if isinstance(p.get("caption"), dict) else p.get("caption")) or ""
                        conn.execute("INSERT OR REPLACE INTO ig VALUES(?,?,?)", (r["uri"], cap, int(p.get("taken_at") or 0)))
    n_t = conn.execute("SELECT count(*) FROM tracks").fetchone()[0]
    n_p = conn.execute("SELECT count(*) FROM playlists").fetchone()[0]
    return {"tracks": n_t, "playlists": n_p}

@dataclass
class Library:
    tracks: dict[str, Track]
    liked_at: dict[str, str]
    playlists: dict[str, tuple[str, str]]            # id -> (name, description)
    kind: dict[str, str]
    members: dict[str, list[str]]                    # playlist_id -> uris
    genres: dict[str, list[str]]                     # artist_id -> genres
    ig: dict[str, tuple[str, int]]                   # uri -> (caption, posted_at)
    _of: dict[str, list[str]] = field(default_factory=dict)

    def playlists_of(self, uri, exclude: set[str] = frozenset()) -> list[str]:
        if not self._of:
            for pid, uris in self.members.items():
                if self.kind[pid] != "user": continue
                for u in uris: self._of.setdefault(u, []).append(pid)
        return [self.playlists[p][0] for p in self._of.get(uri, []) if p not in exclude]

    def genres_of(self, uri) -> list[str]:
        out = []
        for aid, _ in self.tracks[uri].artists:
            out += self.genres.get(aid, [])
        return sorted(set(out))

    def liked_year(self, uri):
        a = self.liked_at.get(uri)
        return int(a[:4]) if a and a[:4].isdigit() else None

    def user_playlist_ids(self):
        return [p for p, k in self.kind.items() if k == "user"]

def load_library(conn=None) -> Library:
    conn = conn or open_db()
    tracks, liked = {}, {}
    for uri, name, aj, album, year, pop, dur, liked_at in conn.execute("SELECT * FROM tracks"):
        tracks[uri] = Track(uri, name, [tuple(a) for a in json.loads(aj)], album, year, pop, dur)
        if liked_at: liked[uri] = liked_at
    playlists, kind, members = {}, {}, {}
    for pid, name, desc, _snap, k in conn.execute("SELECT * FROM playlists"):
        playlists[pid] = (name, desc or ""); kind[pid] = k; members[pid] = []
    for pid, uri, _ in conn.execute("SELECT * FROM membership ORDER BY added_at"):
        if pid in members and uri in tracks: members[pid].append(uri)
    genres = {aid: json.loads(g) for aid, _n, g in conn.execute("SELECT * FROM artist_genres")}
    ig = {uri: (cap, ts) for uri, cap, ts in conn.execute("SELECT * FROM ig")}
    return Library(tracks, liked, playlists, kind, members, genres, ig)

def cached_cards(lib, embedder, conn=None, descriptions=None, keep_existing=False):
    """Production cards (as-deployed: all user playlist names). Embeds the text with each song's
    description (live-descriptions spec 2026-11-02 §5) and returns the plain text, which is what the
    picker reads. The table stores the embedded text, so only changed texts are re-embedded.
    keep_existing: embed only songs with no stored card and leave the others as they are."""
    import numpy as np
    from shortlist import build_cards, CARD_SCHEMA_VERSION
    conn = conn or open_db()
    uris, texts = build_cards(lib)
    etexts = build_cards(lib, descriptions=descriptions)[1] if descriptions else texts
    old = {u: (txt, blob) for u, v, txt, blob in conn.execute("SELECT * FROM cards") if v == CARD_SCHEMA_VERSION}
    todo = [i for i, u in enumerate(uris) if (u not in old if keep_existing else old.get(u, (None,))[0] != etexts[i])]
    if todo:
        vecs = embedder([etexts[i] for i in todo])
        with conn:
            for j, i in enumerate(todo):
                conn.execute("INSERT OR REPLACE INTO cards VALUES(?,?,?,?)",
                             (uris[i], CARD_SCHEMA_VERSION, etexts[i], vecs[j].tobytes()))
            conn.execute("DELETE FROM cards WHERE uri NOT IN (%s)" % ",".join("?" * len(uris)), uris) if uris else None
    rows = {u: (txt, blob) for u, v, txt, blob in conn.execute("SELECT * FROM cards")}
    emb = np.stack([np.frombuffer(rows[u][1], dtype=np.float32) for u in uris]) if uris else np.zeros((0, 384), np.float32)
    return uris, texts, emb

def live_cards(lib, embedder, conn=None):
    """The live app's cards (live-descriptions spec 2026-11-02 §5): (uris, plain texts, embeddings, tag).
    The only live caller of cached_cards, so a refresh never writes plain text back over described cards.
    tag is f"desc-{describe_hash()}" when some card carries a description, "fallback" when the description
    store can't be read (the stored cards are kept as they are), else "plain"."""
    import logging
    from config import load_config
    from describe import describe_hash, described_uris, live_descriptions
    desc = live_descriptions()
    if desc is None:
        uris, texts, emb = cached_cards(lib, embedder, conn, keep_existing=True)
        return uris, texts, emb, "fallback"
    uris, texts, emb = cached_cards(lib, embedder, conn, descriptions=desc)
    used = described_uris(lib, desc)
    if not used and lib.tracks and load_config().get("descriptions", True):
        logging.getLogger("vibes").warning("descriptions on, but none stored for these %d songs (describe %s)",
                                           len(lib.tracks), describe_hash())
    return uris, texts, emb, (f"desc-{describe_hash()}" if used else "plain")
