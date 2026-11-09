import json
import describe
from describe import parse_descriptions, batches, build_user, describe_hash, song_line
from models import Track

def test_parse_keeps_valid_entries_and_normalises_the_rest():
    text = json.dumps({"d": [
        {"n": 1, "basis": "song", "desc": "  slow\x07 hazy r&b  "},
        {"n": "2", "basis": "artist", "desc": "x" * 150},
        {"n": 2, "basis": "song", "desc": "duplicate"},
        {"n": 3, "basis": "maybe", "desc": "bad basis"},
        {"n": 4, "basis": "song", "desc": "   "},
        {"n": 5, "basis": "unknown", "desc": "dropped"},
        {"n": 9, "basis": "song", "desc": "out of range"},
        {"n": "x", "basis": "song", "desc": "not a number"}]})
    assert parse_descriptions(text, 5) == {1: ("song", "slow hazy r&b"), 2: ("artist", "x" * 100),
                                           4: ("unknown", ""), 5: ("unknown", "")}

def test_parse_keeps_complete_entries_from_a_reply_cut_off_mid_entry():
    text = '{"d": [{"n": 1, "basis": "song", "desc": "bright synth pop"}, {"n": 2, "basis": "so'
    assert parse_descriptions(text, 2) == {1: ("song", "bright synth pop")}

def test_parse_returns_nothing_for_non_json():
    assert parse_descriptions("I can't help with that.", 3) == {}

def test_batches_are_shuffled_deterministic_and_cover_every_song():
    uris = [f"spotify:track:{i:03d}" for i in range(45)]
    b = batches(uris)
    assert [len(x) for x in b] == [20, 20, 5]
    assert sorted(u for x in b for u in x) == uris
    assert b == batches(list(reversed(uris)))           # sorted first, so input order cannot matter
    assert b[0] != uris[:20]                             # shuffled, not library order

def test_song_line_and_prompt_use_only_title_artists_album_year():
    t = Track("u", "Song", [("a", "A"), ("b", "B")], "Al", 2019, 50, 1)
    assert song_line(t) == "Song — A, B · album: Al · 2019"
    assert song_line(Track("u", "Song", [("a", "A")], "", None, None, None)) == "Song — A"
    assert build_user([t]).endswith("Songs:\n1. Song — A, B · album: Al · 2019")

def test_describe_hash_changes_with_any_setting(monkeypatch):
    import shortlist
    h = describe_hash()
    monkeypatch.setattr(describe, "BATCH", 10); assert describe_hash() != h
    monkeypatch.setattr(describe, "BATCH", 20); assert describe_hash() == h
    monkeypatch.setattr(shortlist, "SOUND", "vibe: "); assert describe_hash() != h

import re, pytest
from describe import DescStore, describe_library, library_fingerprint, content_hash
from library import Library
from models import FakeLLM

def _desc_lib():
    """25 songs whose playlist names, liked dates and captions use words no describe prompt may carry."""
    tracks = {f"spotify:track:{i:02d}": Track(f"spotify:track:{i:02d}", f"Title{i}", [(f"a{i}", f"Artist{i}")], f"Album{i}", 2000 + i, 1, 1)
              for i in range(25)}
    uris = sorted(tracks)
    return Library(tracks=tracks, liked_at={u: "1987-05-01T00:00:00Z" for u in uris[:10]},
                   playlists={"p1": ("Zebrafog nights", "Quasarmint")}, kind={"p1": "user"},
                   members={"p1": uris[:15]}, genres={}, ig={uris[0]: ("Velvetcrane caption", 0)})

def _reply_for(user):
    n = len(re.findall(r"(?m)^\d+\. ", user.split("Songs:\n", 1)[1]))
    return json.dumps({"d": [{"n": i, "basis": "song", "desc": f"desc {i}"} for i in range(1, n + 1)]})

class EchoLLM:
    """Describes every song it is sent; `first` replies are used before that."""
    def __init__(self, first=()): self.calls, self.first = [], list(first)
    def complete(self, system, user, **kw):
        self.calls.append(user)
        return self.first.pop(0) if self.first else _reply_for(user)

def test_describe_prompts_carry_no_playlist_names_liked_dates_or_captions(tmp_data):
    llm = EchoLLM(); describe_library(_desc_lib(), llm, "fake")
    sent = "\n".join(llm.calls)
    for word in ("Zebrafog", "Quasarmint", "Velvetcrane", "1987", "liked", "ig:", "in:"):
        assert word not in sent, word
    assert "Title3 — Artist3 · album: Album3 · 2003" in sent and len(llm.calls) == 2

def test_a_missing_song_is_asked_again_alone_and_first_answers_are_kept(tmp_data):
    lib = _desc_lib(); first = batches(lib.tracks)[0]
    partial = json.dumps({"d": [{"n": i, "basis": "song", "desc": f"desc {i}"} for i in range(1, 21) if i != 4]})
    retry = json.dumps({"d": [{"n": 1, "basis": "artist", "desc": "retry desc"}]})
    llm = EchoLLM([partial, retry]); got = describe_library(lib, llm, "fake")
    songs = re.findall(r"(?m)^\d+\. .*$", llm.calls[1])
    assert songs == [f"1. {describe.song_line(lib.tracks[first[3]])}"] and llm.calls[1].endswith("Reply with JSON only.")
    assert got[first[3]] == ("artist", "retry desc") and got[first[0]] == ("song", "desc 1")

def test_a_song_still_missing_is_stored_as_failed_and_never_asked_again(tmp_data):
    lib = _desc_lib(); first = batches(lib.tracks)[0]
    partial = json.dumps({"d": [{"n": i, "basis": "song", "desc": f"d{i}"} for i in range(1, 21) if i != 4]})
    describe_library(lib, EchoLLM([partial, "garbage"]), "fake")
    assert DescStore().rows("fake")[first[3]] == ("failed", "")
    llm = FakeLLM([]); assert len(describe_library(lib, llm, "fake")) == 25 and llm.calls == []

def test_an_interrupted_batch_leaves_no_rows(tmp_data):
    lib = _desc_lib(); b = batches(lib.tracks)
    class DiesOnSecondCall(EchoLLM):
        def complete(self, system, user, **kw):
            if len(self.calls) == 1: raise RuntimeError("model went away")
            return super().complete(system, user, **kw)
    with pytest.raises(RuntimeError): describe_library(lib, DiesOnSecondCall(), "fake")
    assert set(DescStore().rows("fake")) == set(b[0])

def test_first_write_records_the_spec_commit_and_time(tmp_data):
    describe_library(_desc_lib(), EchoLLM(), "fake"); s = DescStore()
    assert s.get("spec_commit") not in (None, "") and float(s.get("first_row_at")) > 0

def test_segments_add_up_to_the_runtime(tmp_data):
    s = DescStore(); s.add_segment(100, 160); s.add_segment(1000, 1030)
    assert s.runtime_s() == 90

def test_fingerprint_follows_tracks_and_membership():
    a, b = _desc_lib(), _desc_lib()
    assert library_fingerprint(a) == library_fingerprint(b)
    b.members["p1"] = b.members["p1"][:-1]; assert library_fingerprint(a) != library_fingerprint(b)

def test_content_hash_changes_when_a_description_changes():
    d = {"u1": ("song", "a"), "u2": ("artist", "b")}
    assert content_hash(d) == content_hash(dict(reversed(list(d.items()))))
    assert content_hash(d) != content_hash({**d, "u1": ("song", "c")})

def test_fingerprint_follows_captions_liked_dates_and_playlist_names():
    a = _desc_lib()
    changes = [lambda l: l.ig.update({sorted(l.tracks)[1]: ("new caption", 0)}),
               lambda l: l.liked_at.update({sorted(l.tracks)[20]: "2020-01-01T00:00:00Z"}),
               lambda l: l.playlists.update({"p1": ("Renamed", "Quasarmint")})]
    for change in changes:
        b = _desc_lib(); change(b); assert library_fingerprint(a) != library_fingerprint(b)

from describe import describe_missing

def _asked(llm):
    return [l for c in llm.calls for l in re.findall(r"(?m)^\d+\. (.*)$", c.split("Songs:\n", 1)[1])]

def test_describe_missing_asks_only_for_missing_songs_in_batches_of_20(tmp_data, capsys):
    lib = _desc_lib(); uris = sorted(lib.tracks)                       # 25 songs
    DescStore().put_batch("fake", {u: ("song", "old") for u in uris[:3]})
    DescStore().put_batch("fake", {uris[3]: ("failed", "")})
    llm = EchoLLM(); n = describe_missing(lib, llm, "fake")
    assert n == 21 and [len(re.findall(r"(?m)^\d+\. ", c.split("Songs:\n", 1)[1])) for c in llm.calls] == [20, 1]
    assert not {describe.song_line(lib.tracks[u]) for u in uris[:4]} & set(_asked(llm))
    assert DescStore().rows("fake")[uris[0]] == ("song", "old")
    assert "described 21/21 new songs" in capsys.readouterr().out
    llm2 = FakeLLM([]); assert describe_missing(lib, llm2, "fake") == 0 and llm2.calls == []

def test_describe_missing_honours_max_batches_and_stop(tmp_data):
    lib = _desc_lib()
    llm = EchoLLM(); assert describe_missing(lib, llm, "fake", max_batches=1) == 20 and len(llm.calls) == 1
    assert describe_missing(lib, EchoLLM(), "fake", stop=lambda: True) == 0

def test_describe_missing_stops_between_batches(tmp_data):
    lib = _desc_lib(); llm = EchoLLM()
    assert describe_missing(lib, llm, "fake", stop=lambda: len(llm.calls) >= 1) == 20

def test_describe_library_still_prints_progress_against_the_whole_library(tmp_data, capsys):
    describe_library(_desc_lib(), EchoLLM(), "fake")
    out = capsys.readouterr().out
    assert "described 20/25" in out and "described 25/25" in out
