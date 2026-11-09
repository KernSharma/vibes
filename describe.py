"""Gemma-written one-line descriptions of how each library song sounds (follow-up spec 2026-10-26).
The model sees only title, artists, album and year: never playlists, liked dates or captions."""
from __future__ import annotations
import hashlib, json, logging, random, re, sqlite3, subprocess, time
import shortlist
from paths import data_dir, ROOT

BATCH, SHUFFLE_SEED, TEMPERATURE, MAX_TOKENS, CUT = 20, 0, 0, 1400, 100
BASES = {"song", "artist", "unknown"}
MAX_REFRESH_BATCHES = 10      # one `vibes library refresh` describes at most 200 new songs (~10–15 min on 45 W)
SYSTEM = "You describe songs for a music search index. Reply with JSON only."
RULES = ("For each numbered song, write up to 12 words on how it sounds and feels: tempo, energy, mood, "
         "instruments or style.\n"
         '- If you know the song, describe it and set "basis" to "song".\n'
         '- If you know the artist but not this song, describe the artist\'s usual sound and set "basis" to "artist".\n'
         '- Otherwise set "basis" to "unknown" and "desc" to "".\n'
         "Do not guess from the title's words alone.\n"
         'Reply with JSON only, exactly: {"d": [{"n": 1, "basis": "song", "desc": "..."}]}')
_ENTRY = re.compile(r"\{[^{}]*\}")
_CTRL = re.compile(r"[\x00-\x1f\x7f]")

def describe_hash() -> str:
    """Names the prompt and every setting that shapes a description or its place on the card."""
    cfg = [SYSTEM, RULES, BATCH, SHUFFLE_SEED, TEMPERATURE, MAX_TOKENS, CUT, shortlist.SOUND, shortlist.ARTIST_SOUND]
    return hashlib.sha256(json.dumps(cfg).encode()).hexdigest()[:12]

def song_line(t) -> str:
    s = f"{t.name} — {', '.join(t.artist_names)}"
    if t.album: s += f" · album: {t.album}"
    if t.year: s += f" · {t.year}"
    return s

def build_user(tracks) -> str:
    return RULES + "\n\nSongs:\n" + "\n".join(f"{i + 1}. {song_line(t)}" for i, t in enumerate(tracks))

def batches(uris) -> list[list[str]]:
    """Sorted, then shuffled with a fixed seed: library order follows playlists, and songs from one
    playlist sharing a batch could pick up shared wording."""
    order = sorted(uris); random.Random(SHUFFLE_SEED).shuffle(order)
    return [order[i:i + BATCH] for i in range(0, len(order), BATCH)]

def parse_descriptions(text: str, batch_size: int) -> dict[int, tuple[str, str]]:
    """{n: (basis, desc)}. Entries are read one flat object at a time, so a reply cut off at
    max_tokens keeps its complete entries."""
    out = {}
    for m in _ENTRY.finditer(text or ""):
        try: e = json.loads(m.group(0))
        except json.JSONDecodeError: continue
        try: n = int(e.get("n"))
        except (TypeError, ValueError): continue
        basis = e.get("basis")
        if not 1 <= n <= batch_size or n in out or basis not in BASES: continue
        desc = _CTRL.sub("", str(e.get("desc") or "")).strip()[:CUT].strip()
        out[n] = ("unknown", "") if basis == "unknown" or not desc else (basis, desc)
    return out

SPEC = "docs/superpowers/specs/2026-10-26-song-descriptions-design.md"

def spec_commit() -> str:
    out = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h", "--", SPEC], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"

def library_fingerprint(lib) -> str:
    """Everything the eval's cards and vibes are built from: each song's metadata-only card (title, artists,
    year, liked year, caption, genres), each user playlist's name and description, and its members. A
    refresh mid-run would break the pairing."""
    h = hashlib.sha256()
    for u in sorted(lib.tracks):
        card = shortlist.card_text(lib.tracks[u], [], lib.genres_of(u), lib.liked_year(u), lib.ig.get(u, ("", 0))[0])
        h.update(f"{u}\t{card}\n".encode())
    for p in sorted(lib.user_playlist_ids()):
        h.update(f"#{p}\t{lib.playlists[p][0]}\t{lib.playlists[p][1]}\n".encode())
        for u in sorted(lib.members[p]): h.update(u.encode() + b"\n")
    return h.hexdigest()[:12]

def content_hash(desc: dict) -> str:
    return hashlib.sha256(json.dumps(sorted([u, b, d] for u, (b, d) in desc.items())).encode()).hexdigest()[:12]

def live_descriptions(model_id: str | None = None) -> dict[str, tuple[str, str]] | None:
    """The live app's descriptions (live-descriptions spec 2026-11-02 §4): {} when the switch is off or
    nothing was ever described (the store is not created just to be read). None when the store can't be
    read: callers keep the cards search already has rather than fail a texted request or rewrite them."""
    from config import load_config
    if not load_config().get("descriptions", True) or not (data_dir() / "descriptions.sqlite").exists():
        return {}
    if model_id is None:
        import llm; model_id = llm.MODEL_ID
    try:
        return DescStore().rows(model_id)
    except sqlite3.Error as e:
        logging.getLogger("vibes").warning("descriptions unreadable (%s); keeping the stored cards", type(e).__name__)
        return None

def described_uris(lib, desc: dict) -> set[str]:
    """Library songs whose card carries a description: basis song or artist, with text."""
    return {u for u in lib.tracks if u in desc and desc[u][0] in ("song", "artist") and desc[u][1]}

class DescStore:
    """data/descriptions.sqlite: descriptions plus run metadata (fingerprint, spec commit, segments)."""
    def __init__(self):
        self.conn = sqlite3.connect(data_dir() / "descriptions.sqlite")
        with self.conn:
            self.conn.execute("CREATE TABLE IF NOT EXISTS descriptions(uri TEXT, model_id TEXT, describe_hash TEXT, basis TEXT, "
                              "desc TEXT, at REAL, PRIMARY KEY(uri, model_id, describe_hash))")
            self.conn.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")
    def get(self, key):
        r = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r[0] if r else None
    def set(self, key, value):
        with self.conn: self.conn.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, str(value)))
    def rows(self, model_id) -> dict[str, tuple[str, str]]:
        q = "SELECT uri, basis, desc FROM descriptions WHERE model_id=? AND describe_hash=?"
        return {u: (b, d) for u, b, d in self.conn.execute(q, (model_id, describe_hash()))}
    def put_batch(self, model_id, rows: dict[str, tuple[str, str]]):
        """One transaction, so a batch is all-or-nothing; the very first write also records when, and
        under which spec commit (the pre-registration freeze point, spec header)."""
        now, h = time.time(), describe_hash()
        with self.conn:
            if self.get("first_row_at") is None:
                self.conn.executemany("INSERT OR REPLACE INTO meta VALUES(?,?)", [("first_row_at", str(now)), ("spec_commit", spec_commit())])
            self.conn.executemany("INSERT OR IGNORE INTO descriptions VALUES(?,?,?,?,?,?)",
                                  [(u, model_id, h, b, d, now) for u, (b, d) in rows.items()])
    def add_segment(self, start: float, end: float): self.set(f"segment:{start:.0f}", f"{end:.0f}")
    def runtime_s(self) -> float:
        return sum(float(v) - float(k.split(":", 1)[1]) for k, v in self.conn.execute("SELECT key, value FROM meta WHERE key LIKE 'segment:%'"))

def _ask(llm, tracks, retry=False) -> dict[int, tuple[str, str]]:
    """0-based {index: (basis, desc)} for one request."""
    user = build_user(tracks) + ("\n\nReply with JSON only." if retry else "")
    raw = llm.complete(SYSTEM, user, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, seed=0)
    return {n - 1: v for n, v in parse_descriptions(raw, len(tracks)).items()}

def _describe_batches(lib, llm, model_id, store, todo, have, stop=None, progress=None) -> int:
    """Describe each batch of uris in `todo`; returns how many songs were stored. A song still missing after
    one retry of the missing songs is stored as `failed` and never asked again. stop() is checked before
    each batch; progress(n_stored) runs after each."""
    n = 0
    for batch in todo:
        if stop and stop(): break
        got = _ask(llm, [lib.tracks[u] for u in batch])
        missing = [i for i in range(len(batch)) if i not in got]
        if missing:
            again = _ask(llm, [lib.tracks[batch[i]] for i in missing], retry=True)
            got.update({i: again[j] for j, i in enumerate(missing) if j in again})
        rows = {u: got.get(i, ("failed", "")) for i, u in enumerate(batch)}
        store.put_batch(model_id, rows); have.update(rows); n += len(rows)
        if progress: progress(n)
    return n

def describe_library(lib, llm, model_id: str, store: DescStore | None = None) -> dict[str, tuple[str, str]]:
    """Describe every song not yet stored for (model_id, describe_hash); return all stored rows (the eval)."""
    store = store or DescStore(); have = store.rows(model_id)
    todo = [b for b in batches(lib.tracks) if not all(u in have for u in b)]
    _describe_batches(lib, llm, model_id, store, todo, have,
                      progress=lambda n: print(f"  described {len(have)}/{len(lib.tracks)}", flush=True))
    return store.rows(model_id)

def describe_missing(lib, llm, model_id: str, store: DescStore | None = None,
                     max_batches: int = MAX_REFRESH_BATCHES, stop=None) -> int:
    """Describe only the library songs with no stored row (live-descriptions spec 2026-11-02 §7), batched
    among themselves, at most max_batches batches; returns how many songs were stored."""
    store = store or DescStore(); have = store.rows(model_id)
    todo = batches([u for u in lib.tracks if u not in have])[:max_batches]
    total = sum(len(b) for b in todo)
    return _describe_batches(lib, llm, model_id, store, todo, have, stop=stop,
                             progress=lambda n: print(f"  described {n}/{total} new songs", flush=True))
