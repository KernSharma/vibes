"""Order the songs and create the Spotify playlist."""
from __future__ import annotations
from models import Spotify

def interleave(known: list[str], new: list[str]) -> list[str]:
    out, k, j = [], 0, 0
    while k < len(known) or j < len(new):
        out.extend(known[k:k + 4]); k += 4
        if j < len(new): out.append(new[j]); j += 1
    return out

def build_playlist(sp: Spotify, title: str, uris: list[str]) -> tuple[str, str, bool]:
    pid, url = sp.create_playlist(f"vibe: {title}")
    private = sp.set_private(pid)
    if uris: sp.add_items(pid, uris)
    return pid, url, (not private)
