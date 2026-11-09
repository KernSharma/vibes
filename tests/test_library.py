# tests/test_library.py
import json, sqlite3
from models import FakeSpotify, Track
from library import refresh, open_db, load_library

def T(uri, name, artist=("a1", "Art"), year=2020):
    return Track(uri, name, [artist], "al", year, 50, 1000)

def test_refresh_indexes_liked_playlists_genres_and_ig(tmp_data, tmp_path):
    sp = FakeSpotify()
    a, b, c = T("spotify:track:a", "A"), T("spotify:track:b", "B", ("a2", "Bee")), T("spotify:track:c", "C")
    sp.liked = [(a, "2024-01-01T00:00:00Z")]
    sp.add_playlist("Night drive", [(a, "2024-02-01T00:00:00Z"), (b, "2024-02-02T00:00:00Z")])
    sp.add_playlist("vibe: Sad Drive", [(c, "2024-03-01T00:00:00Z")])
    sp.genres = {"a1": ["indie rock"], "a2": []}
    ig = tmp_path / "ig"; ig.mkdir()
    (ig / "posts.json").write_text(json.dumps([{"code": "X1", "taken_at": 1700000000,
        "music_metadata": {"music_info": {"music_asset_info": {"title": "A", "display_artist": "Art"}}}}]))
    (ig / "matches.csv").write_text("code,taken_at,artist,title,url,uri,spotify,score\nX1,1700000000,Art,A,u,spotify:track:a,s,1.0\n")
    stats = refresh(sp, ig_dir=ig)
    lib = load_library()
    assert set(lib.tracks) == {"spotify:track:a", "spotify:track:b", "spotify:track:c"}
    assert lib.playlists_of("spotify:track:a") == ["Night drive"]       # vibe: playlist excluded
    assert lib.kind["pl2"] == "vibe"
    assert lib.genres_of("spotify:track:a") == ["indie rock"]
    assert lib.ig["spotify:track:a"][0] == ""                            # no caption in posts.json → ""
    assert lib.liked_year("spotify:track:a") == 2024 and lib.liked_year("spotify:track:b") is None
    assert stats["tracks"] == 3 and stats["playlists"] == 2

def test_refresh_is_incremental_by_snapshot(tmp_data, tmp_path):
    sp = FakeSpotify(); a = T("spotify:track:a", "A")
    pid = sp.add_playlist("P", [(a, "t")], snapshot="s1")
    refresh(sp, ig_dir=tmp_path)
    calls = []
    orig = sp.playlist_items
    sp.playlist_items = lambda p: (calls.append(p), orig(p))[1]
    refresh(sp, ig_dir=tmp_path)
    assert calls == []                      # unchanged snapshot → not re-read
    sp.playlists[pid] = sp.playlists[pid].__class__(pid, "P", "", "s2")
    refresh(sp, ig_dir=tmp_path)
    assert calls == [pid]

def test_refresh_rereads_playlist_whose_cached_membership_is_empty(tmp_data, tmp_path):
    sp = FakeSpotify(); a = T("spotify:track:a", "A")
    pid = sp.add_playlist("P", [(a, "t")], snapshot="s1")
    orig = sp.playlist_items
    sp.playlist_items = lambda p: iter(())        # first pass sees no items (e.g. API shape change)
    refresh(sp, ig_dir=tmp_path)
    sp.playlist_items = orig
    refresh(sp, ig_dir=tmp_path)                  # same snapshot, but empty cache → re-read
    assert load_library().members.get(pid) or load_library().playlists  # membership now populated
    import sqlite3
    from library import open_db
    assert open_db().execute("SELECT COUNT(*) FROM membership WHERE playlist_id=?", (pid,)).fetchone()[0] == 1
