"""ntfy pushes with a fixed vocabulary — no model text, no user text, ever."""
from __future__ import annotations
import subprocess, urllib.request
from ledger import ERROR_KINDS

BASE = "https://ntfy.sh"
ALLOWED_TITLES = {"vibe ready", "vibe failed"}
ALLOWED_BODIES = set(ERROR_KINDS)

def topic() -> str | None:
    try:
        out = subprocess.run(["security", "find-generic-password", "-s", "ntfy-topic", "-w"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None

def payload_ready(n_songs: int, url: str, push_link: bool):
    headers = {"Click": url} if push_link and url else {}
    return "vibe ready", f"{int(n_songs)} songs", headers

def payload_failed(error_kind: str):
    if error_kind not in ERROR_KINDS: raise ValueError("push body must be an error_kind")
    return "vibe failed", error_kind, {}

def send(title: str, body: str, headers: dict, topic_name: str | None = None) -> bool:
    assert title in ALLOWED_TITLES and (body in ALLOWED_BODIES or body.endswith(" songs"))
    t = topic_name or topic()
    if not t: return False                     # never POST to https://ntfy.sh/None
    req = urllib.request.Request(f"{BASE}/{t}", data=body.encode(), method="POST",
                                 headers={"Title": title, **headers})
    try:
        with urllib.request.urlopen(req, timeout=15) as r: return 200 <= r.status < 300
    except Exception:
        return False
