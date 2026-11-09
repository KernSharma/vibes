"""Shared types, the two protocols everything depends on, and in-memory fakes."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterator, Protocol

@dataclass(frozen=True)
class Track:
    uri: str
    name: str
    artists: list[tuple[str, str]]          # (artist_id, artist_name)
    album: str
    year: int | None
    popularity: int | None
    duration_ms: int | None

    @property
    def artist_names(self) -> list[str]:
        return [n for _, n in self.artists]

@dataclass(frozen=True)
class Playlist:
    id: str
    name: str
    description: str
    snapshot_id: str

@dataclass(frozen=True)
class Artist:
    id: str
    name: str
    genres: list[str]

class LLM(Protocol):
    def complete(self, system: str, user: str, *, max_tokens: int,
                 temperature: float, seed: int) -> str: ...

class Spotify(Protocol):
    def saved_tracks(self) -> Iterator[tuple[Track, str]]: ...
    def owned_playlists(self) -> list[Playlist]: ...
    def playlist_items(self, playlist_id: str) -> Iterator[tuple[Track, str]]: ...
    def artists(self, ids: list[str]) -> list[Artist]: ...
    def artist_tracks(self, artist_id: str, name: str) -> list[Track]: ...
    def search_track(self, title: str, artist: str, limit: int = 3) -> list[Track]: ...
    def create_playlist(self, name: str) -> tuple[str, str]: ...
    def set_private(self, playlist_id: str) -> bool: ...
    def add_items(self, playlist_id: str, uris: list[str]) -> None: ...

class FakeLLM:
    def __init__(self, replies: list[str]):
        self.replies = list(replies); self.calls: list[dict] = []
    def complete(self, system, user, *, max_tokens, temperature, seed):
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens,
                           "temperature": temperature, "seed": seed})
        if not self.replies:
            raise RuntimeError("FakeLLM out of replies")
        return self.replies.pop(0)

@dataclass
class FakeSpotify:
    catalog: dict[str, Track] = field(default_factory=dict)
    liked: list[tuple[Track, str]] = field(default_factory=list)
    playlists: dict[str, Playlist] = field(default_factory=dict)
    _items: dict[str, list[tuple[Track, str]]] = field(default_factory=dict)
    genres: dict[str, list[str]] = field(default_factory=dict)
    top: dict[str, list[Track]] = field(default_factory=dict)
    public: dict[str, bool] = field(default_factory=dict)
    private_works: bool = True
    _n: int = 0

    def add_playlist(self, name, items, description="", snapshot="s1"):
        self._n += 1; pid = f"pl{self._n}"
        self.playlists[pid] = Playlist(pid, name, description, snapshot)
        self._items[pid] = list(items)
        for t, _ in items: self.catalog.setdefault(t.uri, t)
        return pid
    def saved_tracks(self): return iter(self.liked)
    def owned_playlists(self): return list(self.playlists.values())
    def playlist_items(self, playlist_id): return iter(self._items.get(playlist_id, []))
    def artists(self, ids):
        names = {aid: n for t in self.catalog.values() for aid, n in t.artists}
        return [Artist(i, names.get(i, i), self.genres.get(i, [])) for i in ids]
    def artist_tracks(self, artist_id, name): return list(self.top.get(artist_id, []))
    def search_track(self, title, artist, limit=3):
        tl, al = title.lower(), artist.lower()
        hits = [t for t in self.catalog.values()
                if tl in t.name.lower() or any(al in n.lower() for n in t.artist_names)]
        return hits[:limit]
    def create_playlist(self, name):
        self._n += 1; pid = f"new{self._n}"
        self.playlists[pid] = Playlist(pid, name, "", "s0"); self._items[pid] = []
        self.public[pid] = True
        return pid, f"https://open.spotify.com/playlist/{pid}"
    def set_private(self, playlist_id):
        if self.private_works: self.public[playlist_id] = False
        return not self.public[playlist_id]
    def add_items(self, playlist_id, uris):
        for u in uris: self._items[playlist_id].append((self.catalog[u], "now"))
    def items(self, playlist_id): return [t.uri for t, _ in self._items[playlist_id]]
