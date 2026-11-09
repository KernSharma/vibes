# tests/test_shortlist.py
import numpy as np
from models import Track
from shortlist import card_text, shortlist, CARD_SCHEMA_VERSION

def test_card_text_omits_empty_parts_and_truncates_caption():
    t = Track("u", "Song", [("a", "Artist"), ("b", "Other")], "Al", 2019, 50, 1)
    s = card_text(t, playlist_names=["Night drive", "Aux"], genres=["indie"], liked_year=2024,
                  ig_caption="x" * 200)
    assert s == "Song — Artist, Other (2019) · genres: indie · in: Night drive, Aux · liked 2024 · ig: " + "x" * 80
    assert card_text(t, [], [], None, "") == "Song — Artist, Other (2019)"
    assert CARD_SCHEMA_VERSION == 1

def test_shortlist_ranks_by_cosine_and_caps_k():
    vibe = np.array([1.0, 0.0]); uris = ["a", "b", "c"]
    emb = np.array([[0.0, 1.0], [1.0, 0.0], [0.7, 0.7]])
    out = shortlist(vibe, uris, emb, k=2)
    assert [u for u, _ in out] == ["b", "c"] and out[0][1] > out[1][1]

def test_card_text_puts_a_description_right_after_the_head():
    t = Track("u", "Song", [("a", "Artist")], "Al", 2019, 50, 1)
    assert card_text(t, [], [], 2024, "", description=("song", "slow hazy r&b")) == "Song — Artist (2019) · sound: slow hazy r&b · liked 2024"
    assert card_text(t, [], [], None, "", description=("artist", "warm indie folk")) == "Song — Artist (2019) · artist sound: warm indie folk"
    for d in [("unknown", ""), ("failed", ""), None]:
        assert card_text(t, [], [], None, "", description=d) == "Song — Artist (2019)"
