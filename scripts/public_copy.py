"""Build a publish-ready snapshot of this repo: the files committed at HEAD, minus the working docs and the
generated launchd plist, as one fresh commit with no history and no remote. It is refused if any private
string would go with it: the owner's playlist names and ids, song titles and ids, Instagram captions,
texted vibes, Gemma's descriptions, Spotify keys and tokens, the push topic, or the git email. It prints
categories, lengths and file:line only, never the strings. Nothing is pushed.

usage: .venv/bin/python scripts/public_copy.py DEST [--email ADDRESS]   (ADDRESS: the commit email, e.g. a GitHub no-reply one)
Known-harmless matches (say, a playlist named like a common word) go in data/public_allow.json as
sha256 hex digests of the lowercased string; that file stays private with the rest of data/.
"""
from __future__ import annotations
import hashlib, io, json, pathlib, re, sqlite3, subprocess, sys, tarfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import data_dir                       # noqa: E402

EXCLUDE = ("docs/superpowers/", "launchd/")
MIN_LEN = {"playlist_name": 4, "spotify_id": 22, "track_title": 10, "caption": 10, "vibe_text": 1,
           "description": 20, "secret": 8, "email": 6}
MESSAGE = "Vibes: text a mood, get a playlist from your own Spotify library, picked by a local LLM"

def digest(s: str) -> str:
    return hashlib.sha256(s.strip().lower().encode()).hexdigest()

def secrets() -> list[str]:
    """Spotify app keys from .env, OAuth tokens from .cache*, the ntfy topic from the Keychain."""
    vals = []
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip().startswith("SPOTIPY_CLIENT") and v.strip(): vals.append(v.strip().strip("'\""))
    for cache in ROOT.glob(".cache*"):
        try: tok = json.loads(cache.read_text())
        except (OSError, ValueError): continue
        vals += [str(tok[k]) for k in ("access_token", "refresh_token") if isinstance(tok, dict) and tok.get(k)]
    try:
        topic = subprocess.run(["security", "find-generic-password", "-s", "ntfy-topic", "-w"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        if topic: vals.append(topic)
    except (OSError, subprocess.SubprocessError): pass
    return vals

def needles(data: pathlib.Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    def q(db, sql, cat):
        if (data / db).exists():
            out.extend((cat, (r[0] or "").strip()) for r in sqlite3.connect(data / db).execute(sql))
    q("library.sqlite", "SELECT name FROM playlists", "playlist_name")
    q("library.sqlite", "SELECT id FROM playlists", "spotify_id")
    q("library.sqlite", "SELECT name FROM tracks", "track_title")
    q("library.sqlite", "SELECT substr(uri, 15) FROM tracks", "spotify_id")     # spotify:track:<id>
    q("library.sqlite", "SELECT caption FROM ig", "caption")
    q("requests.sqlite", "SELECT vibe FROM requests", "vibe_text")
    q("descriptions.sqlite", "SELECT desc FROM descriptions", "description")
    out += [("secret", s) for s in secrets()]
    email = subprocess.run(["git", "-C", str(ROOT), "config", "user.email"], capture_output=True, text=True).stdout.strip()
    if email: out.append(("email", email))
    return sorted({(c, s) for c, s in out if len(s) >= MIN_LEN[c]})

def load_allow() -> set[str]:
    p = data_dir() / "public_allow.json"
    return set(json.loads(p.read_text())) if p.exists() else set()

def scan(files: dict[str, str], ndl, allow) -> list[tuple[str, int, str, int]]:
    """(category, needle length, path, line) for every case-insensitive match not allowlisted."""
    low = {p: t.lower() for p, t in files.items()}
    hits = []
    for cat, s in ndl:
        if digest(s) in allow: continue
        key = s.lower()
        for path, text in low.items():
            for m in re.finditer(re.escape(key), text):
                hits.append((cat, len(s), path, text.count("\n", 0, m.start()) + 1))
    return hits

def export() -> dict[str, tuple[bytes, int]]:
    """{path: (bytes, mode)} for the files committed at HEAD, minus EXCLUDE."""
    raw = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", "HEAD"], capture_output=True, check=True).stdout
    out = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        for m in tf.getmembers():
            if m.isfile() and not m.name.startswith(EXCLUDE):
                out[m.name] = (tf.extractfile(m).read(), m.mode)
    return out

def _text(b: bytes) -> str | None:
    if b"\x00" in b: return None
    try: return b.decode("utf-8")
    except UnicodeDecodeError: return None

def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    email = None
    if "--email" in args:
        i = args.index("--email"); email = args[i + 1] if i + 1 < len(args) else ""; del args[i:i + 2]
    if len(args) != 1 or email == "": print(__doc__); return 2
    dest = pathlib.Path(args[0]).expanduser()
    if dest.exists() and any(dest.iterdir()): print(f"{dest} already has files; pick a new folder"); return 2
    files = export()
    texts = {p: t for p, (b, _m) in files.items() if (t := _text(b)) is not None}
    hits = scan(texts, needles(data_dir()), load_allow())
    for cat, n, path, line in hits: print(f"BLOCK {cat:13s} len {n:3d}  {path}:{line}")
    print(f"{len(files)} files ({len(files) - len(texts)} binary, not scanned); {len(hits)} private matches")
    if hits: return 1
    for p, (b, mode) in files.items():
        f = dest / p; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(b); f.chmod(mode & 0o777)
    who = [subprocess.run(["git", "-C", str(ROOT), "config", k], capture_output=True, text=True).stdout.strip()
           for k in ("user.name", "user.email")]
    git = lambda *a: subprocess.run(["git", "-C", str(dest), *a], capture_output=True, text=True, check=True).stdout.strip()
    git("init", "-q", "-b", "main"); git("add", "-A")
    git("-c", f"user.name={who[0] or 'vibes'}", "-c", f"user.email={email or who[1] or 'vibes@localhost'}", "commit", "-q", "-m", MESSAGE)
    print(f"wrote {dest}: one commit {git('rev-parse', '--short', 'HEAD')}, no remote; nothing was pushed")
    return 0

if __name__ == "__main__":
    sys.exit(main())
