"""Pure card text, lazy bge-small embedder, and cosine shortlist."""
from __future__ import annotations
import numpy as np
from models import Track

CARD_SCHEMA_VERSION = 1
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
SOUND, ARTIST_SOUND = "sound: ", "artist sound: "     # description prefixes (follow-up spec 2026-10-26 §5)

def card_text(t: Track, playlist_names: list[str], genres: list[str], liked_year: int | None,
              ig_caption: str, description: tuple[str, str] | None = None) -> str:
    head = f"{t.name} — {', '.join(t.artist_names)}" + (f" ({t.year})" if t.year else "")
    parts = [head]
    if description and description[1] and description[0] in ("song", "artist"):
        parts.append((SOUND if description[0] == "song" else ARTIST_SOUND) + description[1])
    if genres: parts.append("genres: " + ", ".join(genres))
    if playlist_names: parts.append("in: " + ", ".join(playlist_names))
    if liked_year: parts.append(f"liked {liked_year}")
    if ig_caption: parts.append("ig: " + ig_caption[:80])
    return " · ".join(parts)

class Embedder:
    """Loads sentence-transformers only on first use (import costs 5-12 s)."""
    def __init__(self): self._m = None
    def __call__(self, texts: list[str]) -> np.ndarray:
        if self._m is None:
            from sentence_transformers import SentenceTransformer
            self._m = SentenceTransformer(EMBED_MODEL)
        v = self._m.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        return v.astype(np.float32)

RERANK_MODEL = "BAAI/bge-reranker-base"

class Reranker:
    """Eval-only cross-encoder baseline: scores (vibe, card) pairs. CPU keeps scores reproducible."""
    def __init__(self): self._m = None
    def __call__(self, query: str, texts: list[str]) -> np.ndarray:
        if self._m is None:
            from sentence_transformers import CrossEncoder
            self._m = CrossEncoder(RERANK_MODEL, device="cpu")
        return np.asarray(self._m.predict([(query, t) for t in texts], batch_size=32), dtype=np.float32)

def shortlist(vibe_vec: np.ndarray, uris: list[str], embeddings: np.ndarray, k: int) -> list[tuple[str, float]]:
    v = vibe_vec / (np.linalg.norm(vibe_vec) or 1.0)
    e = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-9)
    scores = e @ v
    order = np.argsort(-scores)[:k]
    return [(uris[i], float(scores[i])) for i in order]

def build_cards(lib, exclude_playlists: set[str] = frozenset(), metadata_only: bool = False,
                descriptions: dict | None = None):
    """Return (uris, texts) for every track in the library, honouring the eval hold-out modes.
    descriptions: {uri: (basis, desc)} put on the cards (live-descriptions spec 2026-11-02 §5)."""
    uris, texts = [], []
    for uri, t in lib.tracks.items():
        names = [] if metadata_only else lib.playlists_of(uri, exclude=exclude_playlists)
        cap, _ = lib.ig.get(uri, ("", 0))
        uris.append(uri); texts.append(card_text(t, names, lib.genres_of(uri), lib.liked_year(uri), cap,
                                                  descriptions.get(uri) if descriptions else None))
    return uris, texts
