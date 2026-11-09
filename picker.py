"""Ask the model to choose n songs from a shuffled, numbered shortlist."""
from __future__ import annotations
import json, random, re
from dataclasses import dataclass
from models import LLM

N_KNOWN = 16
MAX_PER_ARTIST = 3
SYSTEM = "You are choosing songs for Kern from his own library. Reply with JSON only."
EXCL_RE = re.compile(r"\bno\s+(rap|hip[- ]?hop|country|metal|edm|pop|jazz|rock|r&b|k-?pop|classical)\b", re.I)

@dataclass
class Picks:
    title: str
    picks: list[tuple[str, str]]       # (uri, why)
    topped_up: int = 0
    fallback: bool = False
    excluded: int = 0
    raw: str = ""

def prompt_hash(n=N_KNOWN) -> str:
    import hashlib
    return hashlib.sha256((SYSTEM + _rules(n)).encode()).hexdigest()[:12]

def _rules(n):
    return (f"Choose exactly {n} songs for this vibe, using only the numbers from the list below. "
            f"Honour exclusions like 'no rap' literally. Use at most {MAX_PER_ARTIST} songs by the same artist. "
            "Give the playlist a 2-6 word title without the word playlist. Keep each 'why' under 12 words.\n"
            'Reply with JSON only, exactly: {"title": "...", "picks": [{"n": 1, "why": "..."}]}')

def exclusion_terms(vibe: str) -> list[str]:
    return [m.group(1).lower() for m in EXCL_RE.finditer(vibe)]

def _sanitize_title(t) -> str:
    t = re.sub(r"[\x00-\x1f\x7f]", "", str(t or "")).strip()[:40]
    return t or "vibe"

def parse_reply(text: str, n_cards: int) -> tuple[str, list[tuple[int, str]]]:
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    m = re.search(r"\{.*\}", body, re.S)
    obj = json.loads(m.group(0) if m else body)
    if not isinstance(obj, dict): raise ValueError("not an object")
    seen, picks = set(), []
    for p in obj.get("picks", []) or []:
        try: n = int(p.get("n"))
        except (TypeError, ValueError, AttributeError): continue
        if 1 <= n <= n_cards and n not in seen:
            seen.add(n); picks.append((n, str(p.get("why", ""))[:120]))
    return _sanitize_title(obj.get("title")), picks

def _genre_hit(genres: list[str], terms: list[str]) -> bool:
    g = " ".join(genres).lower().replace("-", " ")
    return any(t.replace("-", " ") in g for t in terms)

def _shuffled(cards, seed):
    order = list(range(len(cards))); random.Random(seed).shuffle(order)
    return [cards[i] for i in order]

def build_user(vibe: str, cards: list[tuple[str, str, float]], seed: int, n: int) -> str:
    """The picker's user prompt: the rules, then the cards numbered in seed-shuffled order."""
    listing = "\n".join(f"{k + 1}. {c[1]}" for k, c in enumerate(_shuffled(cards, seed)))
    return f"Vibe: {vibe}\n\n{_rules(n)}\n\nSongs:\n{listing}"

def pick(vibe: str, cards: list[tuple[str, str, float]], llm: LLM, seed: int, n: int = N_KNOWN,
         genres_of=None, max_tokens: int = 1200) -> Picks:
    """cards: (uri, text, score) in shortlist rank order."""
    terms = exclusion_terms(vibe)
    allowed = cards if not (terms and genres_of) else [c for c in cards if not _genre_hit(genres_of(c[0]), terms)]
    excluded_pre = len(cards) - len(allowed)
    pool = allowed or cards
    numbered = _shuffled(pool, seed)
    user = build_user(vibe, pool, seed, n)
    raw, title, chosen = "", "vibe", []
    for attempt in range(2):
        try:
            raw = llm.complete(SYSTEM, user if attempt == 0 else user + "\n\nReply with JSON only.",
                               max_tokens=max_tokens, temperature=0.7, seed=seed + attempt)
            title, nums = parse_reply(raw, len(numbered))
            chosen = [(numbered[k - 1][0], why) for k, why in nums][:n]
            break
        except (ValueError, json.JSONDecodeError):
            continue
    fallback = not chosen
    picked = {u for u, _ in chosen}
    topped = 0
    for u, _t, _s in pool:                     # rank order top-up
        if len(chosen) >= n: break
        if u not in picked:
            chosen.append((u, "")); picked.add(u); topped += 1
    if fallback: title, topped = "vibe", n          # spec 4.3: every song is a rank-order top-up
    return Picks(title=title, picks=chosen[:n], topped_up=topped, fallback=fallback,
                 excluded=excluded_pre, raw=raw)
