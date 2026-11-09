"""Poll chat.db for 'vibe: …' texts from the owner, queue them, drain, push."""
from __future__ import annotations
import getpass, json, logging, os, pathlib, re, shutil, sqlite3, time
from logging.handlers import RotatingFileHandler
from paths import data_dir, LOG_DIR, ROOT

CHAT_DB = pathlib.Path.home() / "Library" / "Messages" / "chat.db"
VIBE_RE = re.compile(r"^\s*vibe\s*[:\-]\s*(.+)$", re.I | re.S)
MAX_PER_PASS, MAX_PER_HOUR = 3, 10
log = logging.getLogger("vibes")

def rotate_launchd_logs(max_bytes: int = 1_000_000):
    """launchd's StandardOut/ErrPath files bypass the RotatingFileHandler; cap them at one backup each."""
    for name in ("inbox.out.log", "inbox.err.log"):
        f = LOG_DIR / name
        try:
            if f.exists() and f.stat().st_size > max_bytes:
                f.replace(f.with_suffix(".log.1"))
        except OSError:
            pass

def setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rotate_launchd_logs()
    h = RotatingFileHandler(LOG_DIR / "inbox.log", maxBytes=1_000_000, backupCount=3)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h); log.setLevel(logging.INFO)
    logging.getLogger("spotipy").setLevel(logging.ERROR)   # spotipy warnings can echo request details

def plan_batch(queued: list[str], started_last_hour: int) -> tuple[list[str], list[str]]:
    """(todo, rate_limited): at most MAX_PER_PASS now and MAX_PER_HOUR per rolling hour; the rest fail rate_limited."""
    allow = max(0, min(MAX_PER_PASS, MAX_PER_HOUR - started_last_hour))
    return list(queued[:allow]), list(queued[allow:])

def match_vibe(text: str | None) -> str | None:
    m = VIBE_RE.match(text or "")
    return m.group(1).strip() if m else None

def _decode_attr(blob):
    """Copied from ~/.local/lib/briefing/collect/imessage.py: pull the string out of an NSAttributedString archive."""
    if not blob: return None
    try:
        i = blob.find(b"NSString")
        if i < 0: return None
        j = blob.find(b"+", i)
        if j < 0: return None
        ln = blob[j + 1]
        if ln == 0x81: ln = int.from_bytes(blob[j + 2:j + 4], "little"); start = j + 4
        else: start = j + 2
        return blob[start:start + ln].decode("utf-8", "ignore")
    except Exception:
        return None

def scan_messages(conn, since_rowid: int):
    rows = conn.execute("SELECT ROWID, text, attributedBody FROM message WHERE ROWID>? AND is_from_me=1 ORDER BY ROWID",
                        (since_rowid,)).fetchall()
    maxid = conn.execute("SELECT max(ROWID) FROM message").fetchone()[0] or since_rowid
    out = []
    for rowid, text, body in rows:
        v = match_vibe(text or _decode_attr(body))
        if v: out.append((rowid, v))
    return out, max(maxid, since_rowid)

class Watermark:
    def __init__(self): self.p = data_dir() / "inbox_watermark.json"
    def get(self):
        try: return json.loads(self.p.read_text())["rowid"]
        except (OSError, ValueError, KeyError): return None
    def set(self, rowid: int):
        old = self.get() or 0
        self.p.write_text(json.dumps({"rowid": max(old, int(rowid))}))

class Lock:
    def __init__(self): self.p = data_dir() / "vibes.lock"; self.held = False
    def _pid_alive(self, pid):
        try: os.kill(pid, 0); return True
        except (ProcessLookupError, ValueError): return False
        except PermissionError: return True
    def _holder_pid(self) -> int:
        """pid in the lock file; 0 when missing, empty or unparseable."""
        try: return int(self.p.read_text().strip() or 0)
        except (OSError, ValueError): return 0
    def holder_alive(self) -> bool:
        """True while another live process holds the lock (a pass is mid-drain)."""
        pid = self._holder_pid()
        return bool(pid) and self._pid_alive(pid)
    def acquire(self) -> bool:
        if self.p.exists():
            pid = self._holder_pid()
            try: stale = not pid or not self._pid_alive(pid) or time.time() - self.p.stat().st_mtime > 7200
            except FileNotFoundError: stale = True
            if not stale: return False
            try: self.p.unlink()
            except FileNotFoundError: pass
        try:
            fd = os.open(self.p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            return False
        os.write(fd, str(os.getpid()).encode()); os.close(fd); self.held = True; return True
    def touch(self):
        if self.held: self.p.touch()
    def release(self):
        if self.held: self.p.unlink(missing_ok=True); self.held = False

def _once_per_hour(name) -> bool:
    p = data_dir() / f"{name}_last.json"
    try: last = json.loads(p.read_text())["t"]
    except (OSError, ValueError, KeyError): last = 0
    if time.time() - last < 3600: return False
    p.write_text(json.dumps({"t": time.time()})); return True

def sweep_snapshots():
    tmp = data_dir() / "tmp"
    if tmp.exists():
        for f in tmp.glob("chat-snapshot.db*"): f.unlink(missing_ok=True)

def open_chat_db():
    """(conn, snapshot_path|None). mode=ro first; snapshot only when -shm is missing, once per hour."""
    try:
        conn = sqlite3.connect(f"file:{CHAT_DB}?mode=ro", uri=True)
        conn.execute("SELECT 1 FROM message LIMIT 1"); return conn, None
    except sqlite3.DatabaseError as e:                         # OperationalError and 'file is not a database' alike
        msg = str(e).lower()
        if "unable to open" in msg or "authorization" in msg:
            if _once_per_hour("tcc"): log.warning("chat.db unreadable (TCC?)")
            return None, None
        if "readonly" not in msg and "locked" not in msg:      # only the missing--shm symptom earns a snapshot
            if _once_per_hour("chatdb_error"): log.warning("chat.db open failed: %s", type(e).__name__)
            return None, None
        if pathlib.Path(str(CHAT_DB) + "-shm").exists() or not _once_per_hour("snapshot"):
            return None, None
    tmp = data_dir() / "tmp"; tmp.mkdir(exist_ok=True); os.chmod(tmp, 0o700)
    dst = tmp / "chat-snapshot.db"
    try:
        for suffix in ("", "-wal"):
            src = pathlib.Path(str(CHAT_DB) + suffix)
            if src.exists():
                shutil.copy2(src, str(dst) + suffix); os.chmod(str(dst) + suffix, 0o600)
    except OSError:
        log.warning("snapshot copy failed")                     # at most hourly: gated by _once_per_hour("snapshot") above
        return None, None
    return sqlite3.connect(f"file:{dst}?mode=ro", uri=True), dst

def plist_text() -> str:
    py = ROOT / ".venv" / "bin" / "python"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
\t<key>Label</key>
\t<string>com.kern.vibes.inbox</string>
\t<key>ProgramArguments</key>
\t<array>
\t\t<string>{py}</string>
\t\t<string>{ROOT / 'vibes.py'}</string>
\t\t<string>inbox</string>
\t</array>
\t<key>WorkingDirectory</key>
\t<string>{ROOT}</string>
\t<key>StartInterval</key>
\t<integer>120</integer>
\t<key>RunAtLoad</key>
\t<false/>
\t<key>ProcessType</key>
\t<string>Interactive</string>
\t<key>EnvironmentVariables</key>
\t<dict>
\t\t<key>HOME</key><string>{pathlib.Path.home()}</string>
\t\t<key>USER</key><string>{os.environ.get('USER') or getpass.getuser()}</string>
\t\t<key>LOGNAME</key><string>{os.environ.get('USER') or getpass.getuser()}</string>
\t\t<key>PATH</key><string>/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin</string>
\t</dict>
\t<key>StandardOutPath</key>
\t<string>{LOG_DIR / 'inbox.out.log'}</string>
\t<key>StandardErrorPath</key>
\t<string>{LOG_DIR / 'inbox.err.log'}</string>
</dict>
</plist>
"""

def poll_and_queue(L) -> list[str]:
    """One pass: queue matches, advance watermark. Returns new request ids."""
    sweep_snapshots()
    conn, snap = open_chat_db()
    if conn is None: return []
    try:
        wm = Watermark(); since = wm.get()
        if since is None:
            maxid = conn.execute("SELECT max(ROWID) FROM message").fetchone()[0] or 0
            wm.set(maxid); log.info("watermark initialised"); return []
        matches, maxid = scan_messages(conn, since)
        ids = []
        for rowid, vibe in matches:
            rid = L.enqueue("imessage", vibe, imessage_rowid=rowid)
            if rid: ids.append(rid); log.info("queued request %s from rowid %s", rid, rowid)
        wm.set(maxid)
        return ids
    finally:
        conn.close()
        if snap:
            for suffix in ("", "-wal"): pathlib.Path(str(snap) + suffix).unlink(missing_ok=True)
