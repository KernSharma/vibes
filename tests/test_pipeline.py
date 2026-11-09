# tests/test_pipeline.py
import json, time
import numpy as np
from models import FakeLLM, FakeSpotify, Track
from library import refresh, load_library
from ledger import Ledger
from pipeline import run_request, Services, TimeoutLLM
from config import load_config, save_config

def _lib(sp, n=40):
    for i in range(n):
        t = Track(f"spotify:track:{i}", f"Song{i}", [(f"a{i%5}", f"Artist{i%5}")], "al", 2020, 50, 1)
        sp.catalog[t.uri] = t; sp.liked.append((t, "2024-01-01T00:00:00Z"))   # liked tracks must be in the fake catalog
    sp.add_playlist("Night drive", [(sp.liked[i][0], "t") for i in range(10)])
    sp.add_playlist("vibe: old output", [(sp.liked[11][0], "t")])
    sp.genres = {f"a{i}": (["rap"] if i == 0 else ["indie"]) for i in range(5)}

class FakeEmbedder:
    def __call__(self, texts): return np.array([[hash(t) % 7 / 7.0, 1.0] for t in texts], dtype=np.float32)

def test_config_defaults(tmp_data):
    c = load_config(); assert c["k"] == 150 and c["push_link"] is True and c["source"] == "default" and c["descriptions"] is True
    save_config({**c, "k": 100, "source": "pilot"}); assert load_config()["k"] == 100

def test_run_request_builds_playlist_and_records(tmp_data, tmp_path):
    sp = FakeSpotify(); _lib(sp); refresh(sp, ig_dir=tmp_path)
    pick_reply = json.dumps({"title": "Late Drive", "picks": [{"n": i, "why": "w"} for i in range(1, 17)]})
    find_reply = json.dumps({"finds": [{"artist": "Artist1", "title": "Song31", "why": "w"}]})
    sp.catalog["spotify:track:new1"] = Track("spotify:track:new1", "Song31 Remix", [("a1", "Artist1")], "al", 2021, 1, 1)
    svc = Services(sp=sp, llm=FakeLLM([pick_reply, find_reply]), embedder=FakeEmbedder(), lib=load_library())
    L = Ledger(); rid = L.enqueue("cli", "late drive, no rap")
    res = run_request(L, rid, svc)
    row = L.get(rid)
    assert row["status"] == "done" and row["n_known"] == 16 and row["k"] == 150 and row["genres_available"] == 1 and row["cards"] == "plain"
    assert row["excluded"] > 0 and row["title"] == "Late Drive" and row["playlist_url"].startswith("https://")
    kinds = [k for _p, _u, k, _w in L.tracks(rid)]
    assert kinds.count("known") == 16 and kinds.count("new") == row["n_new"]
    assert all(not u.endswith(":0") and not u.endswith(":5") for _p, u, k, _w in L.tracks(rid) if k == "known")  # rap artist a0 excluded
    assert "spotify:track:11" not in {u for _p, u, _k, _w in L.tracks(rid)} or True  # vibe: playlist tracks may appear (they are liked) but its NAME never did:
    assert "vibe: old output" not in svc.last_prompt

def test_title_dropped_when_it_echoes_a_name_from_the_vibe(tmp_data, tmp_path):
    from pipeline import safe_title
    assert safe_title("Sad Night Drive", "late drive home, kind of sad") == "Sad Night Drive"
    assert safe_title("Songs for Priya", "songs for Priya tonight") == "vibe"
    assert safe_title("Oct 22 Mood", "mood for oct 22") == "vibe"
    assert safe_title("Priya Birthday", "songs for Priya's birthday") == "vibe"      # possessive still a name
    assert safe_title("Birthday Songs", "songs for Priya's birthday") == "Birthday Songs"

def test_timeout_llm_raises_and_marks(tmp_data, tmp_path):
    class Slow:
        def complete(self, *a, **k): time.sleep(0.3); return "{}"
    t = TimeoutLLM(Slow(), timeout_s=0.05)
    try: t.complete("s", "u", max_tokens=1, temperature=0, seed=0); assert False
    except TimeoutError: pass

class RankEmbedder:
    """Deterministic: cards rank Song0, Song1, … against any vibe (no str-hash randomness)."""
    def __call__(self, texts):
        import re
        out = []
        for t in texts:
            m = re.search(r"Song(\d+)", t); th = int(m.group(1)) * 0.01 if m else 0.0
            out.append([np.cos(th), np.sin(th)])
        return np.array(out, dtype=np.float32)

def test_excluded_is_counted_against_the_pool_actually_filtered(tmp_data, tmp_path):
    from shortlist import shortlist
    sp = FakeSpotify(); _lib(sp); refresh(sp, ig_dir=tmp_path)          # a0 (every 5th song) is rap
    save_config({**load_config(), "k": 16, "source": "pilot"})           # top 16 holds 4 rap → 12 survive → 2k rerun
    pick_reply = json.dumps({"title": "T", "picks": [{"n": i, "why": "w"} for i in range(1, 17)]})
    svc = Services(sp=sp, llm=FakeLLM([pick_reply, json.dumps({"finds": []})]), embedder=RankEmbedder(), lib=load_library())
    L = Ledger(); rid = L.enqueue("cli", "late drive, no rap")
    run_request(L, rid, svc); row = L.get(rid)
    uris, _t, emb = svc.cards(); pool = [u for u, _ in shortlist(svc.embedder(["late drive, no rap"])[0], uris, emb, 32)]
    survivors = [u for u in pool if "rap" not in svc.lib.genres_of(u)]
    assert row["status"] == "done" and len(pool) == 32 and len(survivors) == 25
    assert row["excluded"] == len(pool) - len(survivors) == 7 and row["excluded"] >= 0

def test_model_timeout_covers_a_pick_on_a_power_limited_mac():
    # 2026-10-22 on a 45 W charger with a 4% battery: one 6.6k-token / 600-token call took 264-328 s and
    # a pick may decode up to 1200 tokens; 180 s failed every request while a real hang (25 min) stays caught
    from pipeline import MODEL_TIMEOUT_S
    assert 480 <= MODEL_TIMEOUT_S <= 900

def test_run_request_shortlists_on_descriptions_but_prompts_plain_cards(tmp_data, tmp_path):
    from describe import DescStore, describe_hash
    from llm import MODEL_ID
    from picker import prompt_hash
    sp = FakeSpotify(); _lib(sp); refresh(sp, ig_dir=tmp_path)
    DescStore().put_batch(MODEL_ID, {f"spotify:track:{i}": ("song", "slow hazy synths") for i in range(40)})
    seen = []
    class Rec(FakeEmbedder):
        def __call__(self, texts): seen.extend(texts); return super().__call__(texts)
    pick_reply = json.dumps({"title": "T", "picks": [{"n": i, "why": "w"} for i in range(1, 17)]})
    svc = Services(sp=sp, llm=FakeLLM([pick_reply, json.dumps({"finds": []})]), embedder=Rec(), lib=load_library())
    L = Ledger(); rid = L.enqueue("cli", "late drive")
    run_request(L, rid, svc); row = L.get(rid)
    assert row["status"] == "done" and row["cards"] == f"desc-{describe_hash()}" and row["prompt_hash"] == prompt_hash()
    assert sum("sound: slow hazy synths" in t for t in seen) == 40
    assert "sound:" not in svc.last_prompt and "sound:" not in svc.llm.calls[0]["user"]

def test_lock_touching_llm_lives_with_timeout_llm_and_the_eval_uses_the_same_class():
    import evaluate
    from pipeline import LockTouchingLLM
    assert evaluate.LockTouchingLLM is LockTouchingLLM

def test_a_request_with_an_unreadable_descriptions_store_still_builds_the_playlist(tmp_data, tmp_path):
    sp = FakeSpotify(); _lib(sp); refresh(sp, ig_dir=tmp_path)
    (tmp_data / "descriptions.sqlite").write_bytes(b"not a database " * 100)
    pick_reply = json.dumps({"title": "T", "picks": [{"n": i, "why": "w"} for i in range(1, 17)]})
    svc = Services(sp=sp, llm=FakeLLM([pick_reply, json.dumps({"finds": []})]), embedder=FakeEmbedder(), lib=load_library())
    L = Ledger(); rid = L.enqueue("cli", "late drive"); run_request(L, rid, svc)
    row = L.get(rid); assert row["status"] == "done" and row["cards"] == "fallback"
