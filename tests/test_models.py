from models import Track, FakeLLM, FakeSpotify

def T(uri, name="n", artists=(("a1", "Art"),), year=2020):
    return Track(uri=uri, name=name, artists=list(artists), album="al", year=year, popularity=50, duration_ms=1000)

def test_fake_llm_pops_in_order_then_raises():
    llm = FakeLLM(["one", "two"])
    assert llm.complete("s", "u", max_tokens=1, temperature=0, seed=0) == "one"
    assert llm.complete("s", "u", max_tokens=1, temperature=0, seed=0) == "two"
    assert llm.calls[0]["user"] == "u"

def test_fake_spotify_roundtrip():
    sp = FakeSpotify()
    t = T("spotify:track:1", "Song", [("a1", "Artist")])
    sp.catalog[t.uri] = t
    sp.liked.append((t, "2024-01-01T00:00:00Z"))
    pid = sp.add_playlist("Chill", [(t, "2024-02-01T00:00:00Z")])
    assert [p.name for p in sp.owned_playlists()] == ["Chill"]
    assert [tr.uri for tr, _ in sp.playlist_items(pid)] == [t.uri]
    assert sp.search_track("Song", "Artist")[0].uri == t.uri
    nid, url = sp.create_playlist("vibe: x")
    sp.add_items(nid, [t.uri])
    assert sp.items(nid) == [t.uri] and url.startswith("https://open.spotify.com/playlist/")
    assert sp.set_private(nid) is True
