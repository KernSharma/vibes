from spotify_client import track_from_item, SCOPES

def test_scopes_have_no_public_modify():
    assert "playlist-modify-public" not in SCOPES and "user-library-read" in SCOPES

def test_track_from_item_parses_year_and_artists():
    item = {"uri": "spotify:track:x", "name": "S", "popularity": 7, "duration_ms": 5,
            "album": {"name": "A", "release_date": "2019-05-01"},
            "artists": [{"id": "a1", "name": "One"}, {"id": "a2", "name": "Two"}]}
    t = track_from_item(item)
    assert t.year == 2019 and t.artist_names == ["One", "Two"] and t.album == "A"

def test_track_from_item_tolerates_missing_fields():
    t = track_from_item({"uri": "spotify:track:y", "name": "S", "artists": [], "album": {}})
    assert t.year is None and t.popularity is None

def test_open_browser_only_on_a_terminal(monkeypatch):
    import sys
    from spotify_client import _open_browser_default
    class Stdin:
        def __init__(self, tty): self.tty = tty
        def isatty(self): return self.tty
    monkeypatch.setattr(sys, "stdin", Stdin(False)); assert _open_browser_default() is False   # launchd: no browser
    monkeypatch.setattr(sys, "stdin", Stdin(True)); assert _open_browser_default() is True
    monkeypatch.setattr(sys, "stdin", None); assert _open_browser_default() is False


class _Sp403:
    """Batch artists forbidden; single artists lack the genres key (Spotify dev-mode, Oct 2026)."""
    def __init__(self): self.single_calls = 0
    def artists(self, ids): raise Exception("http status: 403, code: -1 - forbidden")
    def artist(self, aid): self.single_calls += 1; return {"id": aid, "name": "N" + aid}

class _Sp403WithGenres(_Sp403):
    def artist(self, aid): self.single_calls += 1; return {"id": aid, "name": "N" + aid, "genres": ["g" + aid]}

def test_artists_batch_403_without_genres_records_empty_once():
    from spotify_client import SpotipyClient
    sp = _Sp403(); c = SpotipyClient(sp=sp)
    out = c.artists(["a", "b", "", "c"])
    assert [a.id for a in out] == ["a", "b", "c"] and all(a.genres == [] for a in out)
    assert sp.single_calls == 1                                # one probe, not one call per artist

def test_artists_batch_403_with_genres_falls_back_per_id(monkeypatch):
    import spotify_client
    monkeypatch.setattr(spotify_client.time, "sleep", lambda s: None)
    sp = _Sp403WithGenres(); c = spotify_client.SpotipyClient(sp=sp)
    out = c.artists(["a", "b"])
    assert [(a.id, a.genres) for a in out] == [("a", ["ga"]), ("b", ["gb"])]

def test_artists_non_403_error_propagates():
    from spotify_client import SpotipyClient
    class Sp:
        def artists(self, ids): raise Exception("http status: 500")
    import pytest
    with pytest.raises(Exception, match="500"): SpotipyClient(sp=Sp()).artists(["a"])


def test_playlist_items_reads_item_or_track_key_and_skips_episodes():
    from spotify_client import SpotipyClient
    class Sp:
        def playlist_items(self, pid, limit, fields):
            assert "item(" in fields and "track(" in fields
            return {"items": [
                {"added_at": "2026-01-01T00:00:00Z", "item": {"uri": "spotify:track:a", "name": "A", "artists": [], "album": {}}},
                {"added_at": "2026-01-02T00:00:00Z", "track": {"uri": "spotify:track:b", "name": "B", "artists": [], "album": {}}},
                {"added_at": "2026-01-03T00:00:00Z", "item": {"uri": "spotify:episode:c", "name": "C", "artists": [], "album": {}}},
                {"added_at": "2026-01-04T00:00:00Z", "item": None},
            ], "next": None}
    got = list(SpotipyClient(sp=Sp()).playlist_items("p"))
    assert [(t.uri, a) for t, a in got] == [("spotify:track:a", "2026-01-01T00:00:00Z"), ("spotify:track:b", "2026-01-02T00:00:00Z")]

def test_artist_tracks_searches_the_artist_and_keeps_only_their_tracks():
    # top-tracks is 403 for this dev-mode app and search allows limit <= 10 (Oct 2026)
    from spotify_client import SpotipyClient
    calls = []
    class Sp:
        def search(self, q, type, limit):
            calls.append((q, type, limit))
            mk = lambda u, aid: {"uri": u, "name": "S", "artists": [{"id": aid, "name": "N"}], "album": {}}
            return {"tracks": {"items": [mk("spotify:track:1", "someone-else"), mk("spotify:track:2", "a1")]}}
    got = SpotipyClient(sp=Sp()).artist_tracks("a1", 'Evil "Conch"')
    assert calls == [('artist:"Evil Conch"', "track", 10)]
    assert [t.uri for t in got] == ["spotify:track:2"]

def _serve_429_then_200(retry_after: str):
    """Local server: the first GET gets 429 with Retry-After, the rest 200. Returns (url, hits)."""
    import http.server, threading
    hits = []
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(1); first = len(hits) == 1
            self.send_response(429 if first else 200)
            if first: self.send_header("Retry-After", retry_after)
            self.send_header("Content-Length", "0"); self.end_headers()
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_port}/v1/search", hits

def test_a_long_retry_after_raises_at_once_instead_of_sleeping_for_hours():
    """Oct 24: Spotify sent 429 with Retry-After 38858 s; the poller slept 10 h holding the model and the lock."""
    import time, pytest, requests
    from spotify_client import mount_capped_retry, SpotifyLimited
    url, hits = _serve_429_then_200("38858")
    s = requests.Session(); mount_capped_retry(s)
    t0 = time.time()
    with pytest.raises(SpotifyLimited) as e: s.get(url, timeout=5)
    assert time.time() - t0 < 3 and len(hits) == 1
    assert e.value.http_status == 429 and e.value.retry_after == 38858

def test_a_short_retry_after_is_still_waited_out():
    import requests
    from spotify_client import mount_capped_retry
    url, hits = _serve_429_then_200("1")
    s = requests.Session(); mount_capped_retry(s)
    assert s.get(url, timeout=5).status_code == 200 and len(hits) == 2
