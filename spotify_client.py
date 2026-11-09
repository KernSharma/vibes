"""SpotipyClient: the only module that talks to Spotify over the network."""
from __future__ import annotations
import sys, time
from urllib3 import Retry
from models import Track, Playlist, Artist
from paths import ROOT

SCOPES = "user-library-read playlist-read-private playlist-modify-private"
MAX_WAIT_S = 60          # longest Retry-After we wait out; Spotify sent 38,858 s on Oct 24

class SpotifyLimited(Exception):
    """Spotify asked us to wait more than MAX_WAIT_S before the next request."""
    http_status = 429
    def __init__(self, retry_after: float):
        super().__init__(f"Retry-After {retry_after:.0f} s"); self.retry_after = retry_after

class CappedRetry(Retry):
    """spotipy's retry policy, except a long Retry-After raises at once. Waiting one out kept the poller
    asleep for 10 h on Oct 24 with the model loaded and the lock held, and no push was sent."""
    def sleep_for_retry(self, response):
        ra = self.get_retry_after(response)
        if ra is not None and ra > MAX_WAIT_S: raise SpotifyLimited(ra)
        return super().sleep_for_retry(response)

def mount_capped_retry(session, retries=3, backoff_factor=0.5):
    """Same settings spotipy's _build_session uses, with CappedRetry in place of its Retry."""
    import requests
    retry = CappedRetry(total=retries, connect=None, read=False, allowed_methods=frozenset(["GET", "POST", "PUT", "DELETE"]),
                        status=retries, backoff_factor=backoff_factor, status_forcelist=(429, 500, 502, 503, 504),
                        retry_after_max=10**7)          # urllib3 clips at 6 h; keep Spotify's own number for the log
    adapter = requests.adapters.HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter); session.mount("https://", adapter)

def _open_browser_default() -> bool:
    """Only a terminal session may pop a browser for OAuth; under launchd there is no browser or stdin."""
    try: return bool(sys.stdin and sys.stdin.isatty())
    except (AttributeError, ValueError): return False

def track_from_item(it: dict) -> Track:
    album = it.get("album") or {}
    rd = album.get("release_date") or ""
    year = int(rd[:4]) if rd[:4].isdigit() else None
    return Track(uri=it["uri"], name=it.get("name", ""),
                 artists=[(a.get("id") or "", a.get("name") or "") for a in it.get("artists", [])],
                 album=album.get("name", ""), year=year,
                 popularity=it.get("popularity"), duration_ms=it.get("duration_ms"))

class SpotipyClient:
    def __init__(self, sp=None):
        if sp is None:
            from dotenv import load_dotenv
            import spotipy
            from spotipy.oauth2 import SpotifyOAuth
            load_dotenv(ROOT / ".env")
            sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
                scope=SCOPES, cache_path=str(ROOT / ".cache"), open_browser=_open_browser_default()),
                retries=3, status_retries=3, backoff_factor=0.5, requests_timeout=30)
            mount_capped_retry(sp._session)
        self.sp = sp
        self._me = None

    def me(self):
        if self._me is None: self._me = self.sp.me()["id"]
        return self._me

    def _pages(self, res):
        while res:
            yield from res["items"]
            res = self.sp.next(res) if res.get("next") else None

    def saved_tracks(self):
        for it in self._pages(self.sp.current_user_saved_tracks(limit=50)):
            if it.get("track") and it["track"].get("uri"):
                yield track_from_item(it["track"]), it.get("added_at", "")

    def owned_playlists(self):
        me = self.me(); out = []
        for p in self._pages(self.sp.current_user_playlists(limit=50)):
            if p and (p.get("owner") or {}).get("id") == me:
                out.append(Playlist(p["id"], p.get("name") or "", p.get("description") or "",
                                    p.get("snapshot_id") or ""))
        return out

    def playlist_items(self, playlist_id):
        # Spotify renamed the entry key `track` -> `item` (Oct 2026); ask for both, read whichever is present.
        f = "uri,name,popularity,duration_ms,album(name,release_date),artists(id,name)"
        res = self.sp.playlist_items(playlist_id, limit=100, fields=f"items(added_at,track({f}),item({f})),next")
        for it in self._pages(res):
            t = it.get("item") or it.get("track")
            if t and (t.get("uri") or "").startswith("spotify:track:"):
                yield track_from_item(t), it.get("added_at", "")

    def artists(self, ids):
        """Artist genres. Dev-mode apps now get 403 on the batch endpoint and no `genres` key on single
        artists; in that case every id is recorded with empty genres so refresh does not retry each pass."""
        ids = [x for x in ids if x]
        if not ids: return []
        out = []
        try:
            for i in range(0, len(ids), 50):
                for a in self.sp.artists(ids[i:i + 50])["artists"]:
                    if a: out.append(Artist(a["id"], a.get("name", ""), list(a.get("genres") or [])))
                time.sleep(0.1)
            return out
        except Exception as e:                                 # spotipy.SpotifyException (403) or network
            if "403" not in str(e): raise
        probe = self.sp.artist(ids[0])
        if "genres" in probe and probe["genres"] is not None:  # batch forbidden but single still carries genres
            for aid in ids:
                a = self.sp.artist(aid); out.append(Artist(a["id"], a.get("name", ""), list(a.get("genres") or [])))
                time.sleep(0.1)
            return out
        return [Artist(aid, probe.get("name", "") if aid == ids[0] else "", []) for aid in ids]

    def artist_tracks(self, artist_id, name):
        """The artist's tracks in Spotify's search order. /artists/{id}/top-tracks is 403 for this app,
        search allows limit <= 10 and tracks carry no popularity (Oct 2026)."""
        q = 'artist:"' + name.replace('"', "") + '"'
        items = self.sp.search(q=q, type="track", limit=10)["tracks"]["items"]
        return [track_from_item(t) for t in items if any(a.get("id") == artist_id for a in t.get("artists", []))]

    def search_track(self, title, artist, limit=3):
        res = self.sp.search(q=f"track:{title} artist:{artist}", type="track", limit=limit)
        items = res["tracks"]["items"]
        if not items:
            items = self.sp.search(q=f"{title} {artist}", type="track", limit=limit)["tracks"]["items"]
        return [track_from_item(t) for t in items]

    def create_playlist(self, name):
        # /users/{id}/playlists returns 403 for this app; /me/playlists works.
        pl = self.sp._post("me/playlists", payload={"name": name, "public": False})
        return pl["id"], pl["external_urls"]["spotify"]

    def set_private(self, playlist_id):
        try: self.sp.playlist_change_details(playlist_id, public=False)
        except Exception: pass
        return self.sp.playlist(playlist_id, fields="public").get("public") is False

    def add_items(self, playlist_id, uris):
        for i in range(0, len(uris), 100):
            self.sp.playlist_add_items(playlist_id, uris[i:i + 100])
