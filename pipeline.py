"""Run one request: shortlist → pick → discover → build → record. Model loaded once per Services."""
from __future__ import annotations
import logging, re, threading, time
from dataclasses import dataclass, field
import numpy as np
from builder import build_playlist, interleave
from config import load_config
from discover import discover
from ledger import Ledger
from library import Library, live_cards
from llm import MODEL_ID
from picker import pick, prompt_hash, N_KNOWN, exclusion_terms
from shortlist import shortlist

log = logging.getLogger("vibes")
MODEL_TIMEOUT_S = 600          # 180 s failed every pick on a 45 W charger (264-328 s calls, 2026-10-22)

class TimeoutLLM:
    """Runs complete() in a worker thread; raises TimeoutError after timeout_s.
    The worker cannot be cancelled (Metal), so callers must os._exit after recording."""
    def __init__(self, inner, timeout_s=MODEL_TIMEOUT_S): self.inner, self.timeout_s = inner, timeout_s
    def complete(self, system, user, **kw):
        out, err = [], []
        def run():
            try: out.append(self.inner.complete(system, user, **kw))
            except Exception as e: err.append(e)
        th = threading.Thread(target=run, daemon=True); th.start(); th.join(self.timeout_s)
        if th.is_alive(): raise TimeoutError("model call exceeded timeout")
        if err: raise err[0]
        return out[0]

class LockTouchingLLM:
    """Refreshes the lock mtime after every model call. The lock goes stale after 2 h, and an eval or a
    refresh that describes songs holds it for a long time; without this the inbox poller takes it and
    loads a second model."""
    def __init__(self, inner, lock): self.inner, self.lock = inner, lock
    def complete(self, system, user, **kw):
        try: return self.inner.complete(system, user, **kw)
        finally: self.lock.touch()

@dataclass
class Services:
    sp: object
    llm: object
    embedder: object
    lib: Library
    model_id: str = MODEL_ID
    last_prompt: str = ""
    _cards: tuple | None = None
    cards_tag: str = "plain"

    def cards(self):
        """(uris, plain texts, embeddings); the embeddings carry descriptions when the switch is on."""
        if self._cards is None:
            uris, texts, emb, self.cards_tag = live_cards(self.lib, self.embedder)
            self._cards = (uris, texts, emb)
        return self._cards

def safe_title(title: str, vibe: str) -> str:
    """Drop the model title if it echoes a word that is capitalised in the vibe (other than the
    vibe's first word) or a digit run from the vibe — names and dates must not reach Spotify."""
    words = vibe.split()
    caps = {p.lower() for w in words[1:] if w[:1].isupper() for p in re.findall(r"[A-Za-z]+", w)}
    digits = set(re.findall(r"\d+", vibe))
    for w in re.findall(r"[A-Za-z]+|\d+", title):
        if w.lower() in caps or (w.isdigit() and w in digits): return "vibe"
    return title

def run_request(L: Ledger, rid: str, svc: Services, timeout_s: float = MODEL_TIMEOUT_S) -> dict:
    row = L.get(rid); vibe = row["vibe"]; t0 = time.time()
    cfg = load_config(); k = int(cfg["k"])
    seed = int(rid[:8], 16)
    uris, texts, emb = svc.cards()
    if not uris:
        L.fail(rid, "no_library"); return L.get(rid)
    llm = TimeoutLLM(svc.llm, timeout_s)
    vibe_vec = svc.embedder([vibe])[0]
    text_of = dict(zip(uris, texts))
    genres_of = svc.lib.genres_of
    genres_available = int(any(svc.lib.genres.values()))
    terms = exclusion_terms(vibe)
    def filtered(kk):
        """(surviving cards, size of the pool they were filtered from)."""
        sl = [(u, text_of[u], s) for u, s in shortlist(vibe_vec, uris, emb, kk)]
        pool_len = len(sl)
        if terms and genres_available:
            sl = [c for c in sl if not any(t.replace("-", " ") in " ".join(genres_of(c[0])).lower().replace("-", " ") for t in terms)]
        return sl, pool_len
    cards, pool_len = filtered(k)
    if len(cards) < N_KNOWN: cards, pool_len = filtered(2 * k)
    excluded = pool_len - len(cards) if terms and genres_available else 0
    svc.last_prompt = "\n".join(c[1] for c in cards)
    picks = pick(vibe, cards, llm, seed=seed, genres_of=None)   # filter already applied here
    picks.excluded = excluded
    picked_cards = [(u, text_of[u]) for u, _ in picks.picks]
    picked_artists = [svc.lib.tracks[u].artist_names for u, _ in picks.picks]
    finds = discover(vibe, picked_cards, picked_artists, set(uris), llm, svc.sp, seed=seed)
    title = safe_title(picks.title, vibe)
    order = interleave([u for u, _ in picks.picks], [u for u, _ in finds])
    why = {**dict(picks.picks), **dict(finds)}; new = {u for u, _ in finds}
    pid, url, mismatch = build_playlist(svc.sp, title, order)
    L.finish(rid, status="done", playlist_id=pid, playlist_url=url, title=title,
             n_known=len(picks.picks), n_new=len(finds), topped_up=picks.topped_up, fallback=picks.fallback,
             excluded=excluded, genres_available=genres_available, public_mismatch=mismatch, k=k,
             model=svc.model_id, prompt_hash=prompt_hash(), cards=svc.cards_tag, seconds=round(time.time() - t0, 1),
             tracks=[(i, u, "new" if u in new else "known", why.get(u, "")) for i, u in enumerate(order)])
    return L.get(rid)
