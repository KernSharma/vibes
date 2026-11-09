# tests/test_live_cards.py
"""Live cards (spec 2026-11-02): described text is embedded, plain text is what the picker reads."""
import numpy as np
from library import refresh, load_library, cached_cards, open_db
from models import FakeSpotify, Track

class RecEmbedder:
    """Records every batch it embeds, and whether the inbox lock was held at that moment."""
    def __init__(self): self.seen, self.locked = [], []
    def __call__(self, texts):
        from inbox import Lock
        self.seen.append(list(texts)); self.locked.append(Lock().p.exists())
        return np.array([[float(len(t)), 1.0] for t in texts], dtype=np.float32)

def _lib(tmp_path, n=6):
    sp = FakeSpotify()
    for i in range(n):
        t = Track(f"spotify:track:{i}", f"Song{i}", [(f"a{i}", f"Artist{i}")], "al", 2020, 1, 1)
        sp.catalog[t.uri] = t; sp.liked.append((t, "2024-01-01T00:00:00Z"))
    sp.add_playlist("Night drive", [(sp.liked[0][0], "t"), (sp.liked[1][0], "t")])
    refresh(sp, ig_dir=tmp_path)
    return load_library()

REF_TEXT0 = "Song0 — Artist0 (2020) · in: Night drive · liked 2024"

def _stored():
    return {u: t for u, _v, t, _b in open_db().execute("SELECT * FROM cards")}

def test_reference_cached_cards_without_descriptions(tmp_data, tmp_path):
    lib = _lib(tmp_path); e = RecEmbedder()
    uris, texts, emb = cached_cards(lib, e)
    assert texts[uris.index("spotify:track:0")] == REF_TEXT0
    assert e.seen == [texts] and emb.shape == (6, 2)
    assert _stored() == dict(zip(uris, texts))
    e2 = RecEmbedder(); assert cached_cards(lib, e2)[1] == texts and e2.seen == []

def test_described_text_is_embedded_and_plain_text_returned(tmp_data, tmp_path):
    lib = _lib(tmp_path); e = RecEmbedder()
    desc = {"spotify:track:0": ("song", "slow hazy synths"), "spotify:track:1": ("unknown", "")}
    uris, texts, emb = cached_cards(lib, e, descriptions=desc)
    assert texts[uris.index("spotify:track:0")] == REF_TEXT0
    embedded = dict(zip(uris, e.seen[0]))
    assert embedded["spotify:track:0"] == "Song0 — Artist0 (2020) · sound: slow hazy synths · in: Night drive · liked 2024"
    assert embedded["spotify:track:1"] == texts[uris.index("spotify:track:1")]
    assert _stored()["spotify:track:0"] == embedded["spotify:track:0"]

def test_turning_descriptions_on_reembeds_only_described_songs(tmp_data, tmp_path):
    lib = _lib(tmp_path); cached_cards(lib, RecEmbedder())
    desc = {"spotify:track:2": ("artist", "bright guitar pop")}
    e = RecEmbedder(); cached_cards(lib, e, descriptions=desc)
    assert e.seen == [["Song2 — Artist2 (2020) · artist sound: bright guitar pop · liked 2024"]]
    e2 = RecEmbedder(); cached_cards(lib, e2, descriptions=desc); assert e2.seen == []

from config import load_config, save_config
from describe import DescStore, live_descriptions, described_uris

def test_live_descriptions_empty_when_nothing_stored_and_creates_no_file(tmp_data):
    assert live_descriptions("fake") == {} and not (tmp_data / "descriptions.sqlite").exists()

def test_live_descriptions_follow_the_switch(tmp_data):
    DescStore().put_batch("fake", {"u1": ("song", "calm piano")})
    assert live_descriptions("fake") == {"u1": ("song", "calm piano")}
    save_config({**load_config(), "descriptions": False})
    assert live_descriptions("fake") == {}

def test_an_unreadable_store_reads_as_none_not_as_empty(tmp_data, caplog):
    (tmp_data / "descriptions.sqlite").write_bytes(b"not a database " * 100)
    assert live_descriptions("fake") is None
    assert "descriptions unreadable (DatabaseError)" in caplog.text

def test_described_uris_counts_only_song_and_artist_rows_with_text(tmp_data, tmp_path):
    lib = _lib(tmp_path)
    desc = {"spotify:track:0": ("song", "a"), "spotify:track:1": ("artist", "b"), "spotify:track:2": ("unknown", ""),
            "spotify:track:3": ("failed", ""), "spotify:track:gone": ("song", "c")}
    assert described_uris(lib, desc) == {"spotify:track:0", "spotify:track:1"}

from describe import describe_hash
from llm import MODEL_ID

def test_live_cards_embed_described_text_return_plain_text_and_name_the_descriptions(tmp_data, tmp_path, caplog):
    from library import live_cards
    lib = _lib(tmp_path)
    e0 = RecEmbedder(); assert live_cards(lib, e0)[3] == "plain"                    # nothing stored yet
    assert "descriptions on, but none stored" in caplog.text
    DescStore().put_batch(MODEL_ID, {"spotify:track:0": ("song", "slow hazy synths")})
    e = RecEmbedder(); uris, texts, emb, tag = live_cards(lib, e)
    assert tag == f"desc-{describe_hash()}" and len(e.seen) == 1 and "sound: slow hazy synths" in e.seen[0][0]
    assert not any("sound:" in t for t in texts)
    e2 = RecEmbedder(); assert live_cards(lib, e2)[3] == tag and e2.seen == []      # nothing to re-embed
    save_config({**load_config(), "descriptions": False})
    e3 = RecEmbedder(); assert live_cards(lib, e3)[3] == "plain" and e3.seen == [[REF_TEXT0]]

def _corrupt_store(tmp_data):
    p = tmp_data / "descriptions.sqlite"; p.unlink(missing_ok=True); p.write_bytes(b"not a database " * 100)

def test_keep_existing_embeds_only_songs_with_no_stored_card(tmp_data, tmp_path):
    lib = _lib(tmp_path); cached_cards(lib, RecEmbedder(), descriptions={"spotify:track:0": ("song", "slow hazy synths")})
    with open_db() as c: c.execute("DELETE FROM cards WHERE uri='spotify:track:5'")
    e = RecEmbedder(); uris, texts, emb = cached_cards(lib, e, keep_existing=True)
    assert e.seen == [[texts[uris.index("spotify:track:5")]]]
    assert "sound: slow hazy synths" in _stored()["spotify:track:0"] and emb.shape == (6, 2)

def test_an_unreadable_store_keeps_the_stored_embeddings(tmp_data, tmp_path, caplog):
    from library import live_cards
    lib = _lib(tmp_path)
    DescStore().put_batch(MODEL_ID, {"spotify:track:0": ("song", "slow hazy synths")})
    live_cards(lib, RecEmbedder()); before = _stored()
    _corrupt_store(tmp_data); caplog.clear()
    e = RecEmbedder(); uris, texts, emb, tag = live_cards(lib, e)
    assert e.seen == [] and _stored() == before and tag == "fallback"
    assert texts[uris.index("spotify:track:0")] == REF_TEXT0 and "none stored" not in caplog.text
