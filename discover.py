"""Propose songs outside the library, verify each against Spotify search."""
from __future__ import annotations
import json, re
from difflib import SequenceMatcher
from models import LLM, Spotify

ACCEPT = 0.85
SYSTEM = "You suggest songs for Kern that are NOT already in his library. Reply with JSON only."

_PAREN = re.compile(r"[\(\[].*?[\)\]]"); _SUFFIX = re.compile(r"\s[-–]\s.*$"); _FEAT = re.compile(r"\b(feat|ft|featuring|with)\b.*$")
def normalize(s):
    s = _PAREN.sub("", s.lower()); s = _SUFFIX.sub("", s); s = _FEAT.sub("", s)
    s = re.sub(r"[^a-z0-9 ]", "", s); return re.sub(r"\s+", " ", s).strip()
def _sim(a, b): return SequenceMatcher(None, a, b).ratio()
def score_match(title, artist, cand_title, cand_artists):
    t = _sim(normalize(title), normalize(cand_title)); na = normalize(artist)
    cands = [normalize(c) for c in cand_artists]
    a = max([_sim(na, c) for c in cands] + [1.0 if na and na in " ".join(cands) else 0.0])
    return round(0.6 * t + 0.4 * a, 3)

def _parse(text):
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    m = re.search(r"\{.*\}", body, re.S)
    obj = json.loads(m.group(0) if m else body)
    out = []
    for f in (obj.get("finds") or []) if isinstance(obj, dict) else []:
        if isinstance(f, dict) and f.get("artist") and f.get("title"):
            out.append((str(f["artist"])[:80], str(f["title"])[:120], str(f.get("why", ""))[:120]))
    return out

def repeated_artists(picked_artists: list[list[str]]) -> set[str]:
    """Artist names on more than one pick. The proposer may not use them, and neither may the eval's baseline."""
    from collections import Counter
    return {a for a, c in Counter(a for names in picked_artists for a in names).items() if c > 1}

def discover(vibe: str, picked_cards: list[tuple[str, str]], picked_artists: list[list[str]],
             visible_uris: set[str], llm: LLM, sp: Spotify, seed: int, n: int = 4,
             proposals: int = 10) -> list[tuple[str, str]]:
    """picked_cards: (uri, card text) shown to the model; picked_artists: artist names per pick (from the library,
    not parsed back out of card text)."""
    repeated = sorted(repeated_artists(picked_artists))
    user = (f"Vibe: {vibe}\n\nKern's chosen songs for this vibe:\n" +
            "\n".join(f"- {t}" for _u, t in picked_cards) +
            f"\n\nPropose {proposals} real songs that fit beside these but are NOT by: {', '.join(repeated) or 'none'}. "
            'Reply with JSON only, exactly: {"finds": [{"artist": "...", "title": "...", "why": "..."}]}')
    try:
        found = _parse(llm.complete(SYSTEM, user, max_tokens=900, temperature=0.8, seed=seed))
    except (ValueError, json.JSONDecodeError):      # model garbage → no finds; real failures propagate
        return []
    out, seen = [], set()
    for artist, title, why in found:
        if len(out) >= n: break
        for hit in sp.search_track(title, artist, limit=3):
            if hit.uri in visible_uris or hit.uri in seen: continue
            if score_match(title, artist, hit.name, hit.artist_names) >= ACCEPT:
                out.append((hit.uri, why)); seen.add(hit.uri); break
    return out
