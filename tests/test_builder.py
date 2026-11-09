from builder import interleave, build_playlist
from models import FakeSpotify, Track

def test_interleave_puts_new_in_slots_5_10_15_20_and_closes_gaps():
    known = [f"k{i}" for i in range(16)]
    assert interleave(known, ["n1", "n2", "n3", "n4"]) == known[:4] + ["n1"] + known[4:8] + ["n2"] + known[8:12] + ["n3"] + known[12:16] + ["n4"]
    assert interleave(known, ["n1"]) == known[:4] + ["n1"] + known[4:]
    assert interleave(known, []) == known

def test_build_playlist_no_description_and_private_readback():
    sp = FakeSpotify(); sp.private_works = False
    for i in range(3): sp.catalog[f"spotify:track:{i}"] = Track(f"spotify:track:{i}", "s", [("a", "A")], "al", 2020, 1, 1)
    pid, url, mismatch = build_playlist(sp, "Late Drive", [f"spotify:track:{i}" for i in range(3)])
    assert sp.playlists[pid].name == "vibe: Late Drive" and sp.playlists[pid].description == ""
    assert sp.items(pid) == [f"spotify:track:{i}" for i in range(3)] and mismatch is True
