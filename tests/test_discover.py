import json
from models import FakeLLM, FakeSpotify, Track
from discover import discover, score_match, normalize

def test_score_match_copied_from_ig_to_spotify():
    assert score_match("Blinding Lights", "The Weeknd", "Blinding Lights", ["The Weeknd"]) >= 0.95
    assert score_match("Blinding Lights", "The Weeknd", "Save Your Tears", ["The Weeknd"]) < 0.85
    assert normalize("Song (feat. X) - Remastered") == "song"

def test_discover_verifies_and_filters_visible(tmp_data):
    sp = FakeSpotify()
    for i, (n, a) in enumerate([("Glasshouse", "Marlo Vance"), ("Low Tide", "Marlo Vance"), ("Paper Moons", "Marlo Vance")]):
        sp.catalog[f"spotify:track:{i}"] = Track(f"spotify:track:{i}", n, [("fo", a)], "Harbor", 2016, 80, 1)
    reply = json.dumps({"finds": [{"artist": "Marlo Vance", "title": "Glasshouse", "why": "w"},
                                  {"artist": "Marlo Vance", "title": "Low Tide", "why": "w"},
                                  {"artist": "Nobody", "title": "Does Not Exist", "why": "w"},
                                  {"artist": "Marlo Vance", "title": "Paper Moons", "why": "w"}]})
    out = discover("sad", [("spotify:track:9", "Driftwood — Marlo Vance (2016)")], [["Marlo Vance"]], visible_uris={"spotify:track:0"},
                   llm=FakeLLM([reply]), sp=sp, seed=1, n=2)
    assert [u for u, _ in out] == ["spotify:track:1", "spotify:track:2"]      # Glasshouse visible → skipped; Nobody → no hit

def test_discover_returns_fewer_when_unverified(tmp_data):
    out = discover("x", [], [], set(), FakeLLM(["garbage"]), FakeSpotify(), seed=1, n=4)
    assert out == []

def test_discover_does_not_swallow_runtime_errors(tmp_data):
    import pytest
    with pytest.raises(RuntimeError):
        discover("x", [], [], set(), FakeLLM([]), FakeSpotify(), seed=1, n=4)     # out of replies → real failure

def test_discover_repeated_artists_come_from_picked_artists_not_card_text(tmp_data):
    llm = FakeLLM([json.dumps({"finds": []})])
    cards = [("spotify:track:1", "A — Someone Else (2001)"), ("spotify:track:2", "B — Someone Else (2002)")]
    discover("x", cards, [["Marlo Vance", "Guest"], ["Marlo Vance"]], set(), llm, FakeSpotify(), seed=1)
    user = llm.calls[0]["user"]
    assert "NOT by: Marlo Vance." in user and "Someone Else" not in user.split("NOT by:")[1]
