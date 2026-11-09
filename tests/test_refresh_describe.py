# tests/test_refresh_describe.py
"""`vibes library refresh` describing new songs (live-descriptions spec 2026-11-02 §7). Fakes only."""
import json, re
import numpy as np
import pytest
import llm, vibes
from config import load_config, save_config
from describe import DescStore
from inbox import Lock
from ledger import Ledger
from library import refresh, load_library
from llm import MODEL_ID, ModelBusy
from models import FakeSpotify, Track

class RecEmbedder:
    def __init__(self): self.seen, self.locked = [], []
    def __call__(self, texts):
        self.seen.append(list(texts)); self.locked.append(Lock().p.exists())
        return np.array([[float(len(t)), 1.0] for t in texts], dtype=np.float32)

class DescLLM:
    """Describes every song it is sent; raises `exc` on call number `fail_on` (1-based)."""
    def __init__(self, fail_on=None, exc=None): self.calls, self.fail_on, self.exc = [], fail_on, exc
    def complete(self, system, user, **kw):
        self.calls.append(user)
        if self.fail_on == len(self.calls): raise self.exc
        n = len(re.findall(r"(?m)^\d+\. ", user.split("Songs:\n", 1)[1]))
        return json.dumps({"d": [{"n": i, "basis": "song", "desc": f"warm tape hiss {i}"} for i in range(1, n + 1)]})

def _fake_spotify(n=30):
    sp = FakeSpotify()
    for i in range(n):
        t = Track(f"spotify:track:{i}", f"Zebrafog {i}", [(f"a{i}", f"Quasarmint {i}")], "al", 2020, 1, 1)
        sp.catalog[t.uri] = t; sp.liked.append((t, "2024-01-01T00:00:00Z"))
    return sp

def _lib(tmp_path, n=30):
    refresh(_fake_spotify(n), ig_dir=tmp_path); return load_library()

def _in_search(e):
    return sum("sound: warm tape hiss" in t for batch in e.seen for t in batch)

def _private(out):
    return any(w in out for w in ("Zebrafog", "Quasarmint", "warm tape"))

@pytest.fixture
def env(tmp_data, monkeypatch):
    """A 45 W charger, a guard that passes, and a describer factory that records how it was built."""
    state = {"built": 0, "llm": DescLLM(), "lock_held": None, "awake": 0}
    monkeypatch.setattr(vibes, "_keep_awake", lambda: state.__setitem__("awake", state["awake"] + 1))
    # never build the real services (Spotify client, model) in these tests, even by accident
    monkeypatch.setattr(vibes, "_services", lambda lib=None: (_ for _ in ()).throw(AssertionError("services must not load")))
    monkeypatch.setattr(vibes, "charger_watts", lambda: 45)
    monkeypatch.setattr(llm, "guard_reason", lambda: None)
    def factory(lock):
        state["built"] += 1; state["lock_held"] = lock.held; return state["llm"]
    monkeypatch.setattr(vibes, "_describer_llm", factory)
    return state

def test_success_describes_new_songs_then_embeds_them_under_the_lock(env, tmp_path, capsys):
    lib = _lib(tmp_path); e = RecEmbedder()
    assert vibes.describe_and_embed(lib, e) == 0
    out = capsys.readouterr().out
    assert env["built"] == 1 and env["lock_held"] is True and len(env["llm"].calls) == 2 and env["awake"] == 1
    assert "Describing 30 new songs (about 3 minutes)" in out and "30 songs use descriptions in search" in out
    assert _in_search(e) == 30 and all(e.locked) and not Lock().p.exists() and not _private(out)

def test_nothing_new_to_describe_loads_no_model(env, tmp_path):
    lib = _lib(tmp_path)
    DescStore().put_batch(MODEL_ID, {u: ("song", "warm tape hiss") for u in lib.tracks})
    e = RecEmbedder()
    assert vibes.describe_and_embed(lib, e) == 0 and env["built"] == 0 and _in_search(e) == 30

def test_lock_held_skips_describing_and_embedding(env, tmp_path, capsys):
    lib = _lib(tmp_path); held = Lock(); assert held.acquire()
    e = RecEmbedder()
    try: assert vibes.describe_and_embed(lib, e) == 0
    finally: held.release()
    out = capsys.readouterr().out
    assert env["built"] == 0 and e.seen == [] and "Vibes is busy" in out and "30 new songs" in out

@pytest.mark.parametrize("patch, reason", [
    (("charger_watts", 20), "not on a 40 W or bigger charger"),
    (("charger_watts", None), "not on a 40 W or bigger charger"),
    (("guard_reason", "model_busy"), "another big model is running"),
    (("guard_reason", "model_missing"), "the model isn't downloaded"),
    (("guard_reason", RuntimeError("vm_stat")), "couldn't check memory"),
])
def test_a_mac_that_cannot_run_the_model_skips_describing_but_still_embeds(env, tmp_path, monkeypatch, capsys, patch, reason):
    name, value = patch
    if name == "charger_watts": monkeypatch.setattr(vibes, "charger_watts", lambda: value)
    elif isinstance(value, Exception): monkeypatch.setattr(llm, "guard_reason", lambda: (_ for _ in ()).throw(value))
    else: monkeypatch.setattr(llm, "guard_reason", lambda: value)
    lib = _lib(tmp_path); e = RecEmbedder()
    assert vibes.describe_and_embed(lib, e) == 0
    out = capsys.readouterr().out
    assert env["built"] == 0 and env["awake"] == 0 and f"30 new songs not described yet ({reason})" in out
    assert len(e.seen) == 1 and _in_search(e) == 0 and all(e.locked)

def test_switch_off_loads_no_model(env, tmp_path, capsys):
    save_config({**load_config(), "descriptions": False})
    lib = _lib(tmp_path); e = RecEmbedder()
    assert vibes.describe_and_embed(lib, e) == 0 and env["built"] == 0 and _in_search(e) == 0
    assert "Describing" not in capsys.readouterr().out

def test_a_texted_vibe_stops_describing_and_search_still_updates(env, tmp_path, capsys):
    lib = _lib(tmp_path); Ledger().enqueue("imessage", "x", imessage_rowid=1)
    e = RecEmbedder()
    assert vibes.describe_and_embed(lib, e) == 0
    assert env["llm"].calls == [] and len(e.seen) == 1
    assert "Stopped early so your vibe can run; 30 songs left for the next refresh." in capsys.readouterr().out

def test_a_queued_cli_request_does_not_stop_describing(env, tmp_path):
    lib = _lib(tmp_path); Ledger().enqueue("cli", "x")
    assert vibes.describe_and_embed(lib, RecEmbedder()) == 0 and len(env["llm"].calls) == 2

def test_a_big_backlog_is_capped_per_refresh(env, tmp_path, monkeypatch, capsys):
    import describe
    monkeypatch.setattr(describe, "MAX_REFRESH_BATCHES", 1)
    lib = _lib(tmp_path)
    assert vibes.describe_and_embed(lib, RecEmbedder()) == 0
    out = capsys.readouterr().out
    assert len(env["llm"].calls) == 1 and "Describing 20 of 30 new songs (about 2 minutes)" in out and "described 20 new songs; 10 left for the next refresh" in out

def test_another_model_appearing_stops_without_embedding(env, tmp_path, capsys):
    env["llm"] = DescLLM(fail_on=2, exc=ModelBusy(123, 30.0))
    lib = _lib(tmp_path); e = RecEmbedder()
    assert vibes.describe_and_embed(lib, e) == 1
    assert e.seen == [] and not Lock().p.exists() and "another big model started" in capsys.readouterr().out
    assert len(DescStore().rows(MODEL_ID)) == 20                       # the finished batch is kept

def test_another_error_keeps_finished_batches_and_still_embeds(env, tmp_path, capsys):
    env["llm"] = DescLLM(fail_on=2, exc=ValueError("bad"))
    lib = _lib(tmp_path); e = RecEmbedder()
    assert vibes.describe_and_embed(lib, e) == 1
    assert _in_search(e) == 20 and "describing failed (ValueError)" in capsys.readouterr().out

@pytest.mark.parametrize("exc, code", [(TimeoutError("model call exceeded timeout"), 1), (KeyboardInterrupt(), 130)])
def test_a_timeout_or_ctrl_c_exits_hard_without_embedding(env, tmp_path, monkeypatch, exc, code):
    env["llm"] = DescLLM(fail_on=1, exc=exc)
    monkeypatch.setattr(vibes.os, "_exit", lambda c: (_ for _ in ()).throw(SystemExit(c)))
    lib = _lib(tmp_path); e = RecEmbedder()
    with pytest.raises(SystemExit) as ex: vibes.describe_and_embed(lib, e)
    assert ex.value.code == code and e.seen == [] and not Lock().p.exists()

def test_a_request_right_after_a_refresh_embeds_nothing(env, tmp_path):
    from library import live_cards
    lib = _lib(tmp_path); vibes.describe_and_embed(lib, RecEmbedder())
    e = RecEmbedder(); live_cards(load_library(), e); assert e.seen == []

def test_library_refresh_command_prints_counts_only(env, tmp_path, monkeypatch, capsys):
    import library, shortlist, spotify_client
    real = library.refresh
    monkeypatch.setattr(library, "refresh", lambda sp: real(sp, ig_dir=tmp_path))
    monkeypatch.setattr(spotify_client, "SpotipyClient", lambda: _fake_spotify(5))
    monkeypatch.setattr(shortlist, "Embedder", RecEmbedder)
    assert vibes.main(["library", "refresh"]) == 0
    out = capsys.readouterr().out
    assert "5 tracks, 0 playlists" in out and "5 cards embedded; 5 songs use descriptions in search" in out and not _private(out)

def test_charger_watts_reads_pmset(monkeypatch):
    import subprocess
    class R: stdout = "Currently drawing from 'AC Power'\n Wattage = 45W\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    assert vibes.charger_watts() == 45
    R.stdout = "Now drawing from 'Battery Power'\n"
    assert vibes.charger_watts() is None

def test_descriptions_on_and_off_save_only_the_switch_and_reembed_under_the_lock(env, tmp_path, monkeypatch, capsys):
    import shortlist
    lib = _lib(tmp_path)
    save_config({**load_config(), "k": 200, "source": "pilot"})
    DescStore().put_batch(MODEL_ID, {u: ("song", "warm tape hiss") for u in list(lib.tracks)[:12]})
    made = []
    monkeypatch.setattr(shortlist, "Embedder", lambda: made.append(RecEmbedder()) or made[-1])
    assert vibes.main(["descriptions", "on"]) == 0
    out = capsys.readouterr().out
    assert "Descriptions on: 12 songs use them in search, 18 don't." in out and not _private(out)
    assert _in_search(made[-1]) == 12 and all(made[-1].locked)
    assert vibes.main(["descriptions", "off"]) == 0
    cfg = load_config()
    assert cfg["descriptions"] is False and cfg["k"] == 200 and cfg["source"] == "pilot"
    assert "Descriptions off." in capsys.readouterr().out
    assert len(made[-1].seen) == 1 and len(made[-1].seen[0]) == 12 and _in_search(made[-1]) == 0
    assert not Lock().p.exists()

def test_descriptions_switch_refuses_while_vibes_is_busy(env, tmp_path, capsys):
    _lib(tmp_path); held = Lock(); assert held.acquire()
    try: assert vibes.main(["descriptions", "off"]) == 3
    finally: held.release()
    assert load_config()["descriptions"] is True and "Vibes is busy right now; try again in a few minutes." in capsys.readouterr().out

def test_descriptions_status_counts_without_locking_or_embedding(env, tmp_path, monkeypatch, capsys):
    import shortlist
    lib = _lib(tmp_path)
    DescStore().put_batch(MODEL_ID, {u: ("song", "warm tape hiss") for u in list(lib.tracks)[:12]})
    monkeypatch.setattr(shortlist, "Embedder", lambda: (_ for _ in ()).throw(AssertionError("status must not embed")))
    held = Lock(); assert held.acquire()
    try: assert vibes.main(["descriptions", "status"]) == 0
    finally: held.release()
    assert "Descriptions on: 12 songs use them in search, 18 don't." in capsys.readouterr().out
    assert vibes.main(["descriptions", "maybe"]) == 1

def test_an_unreadable_store_skips_describing_and_keeps_search_as_is(env, tmp_path, tmp_data, capsys):
    lib = _lib(tmp_path)
    (tmp_data / "descriptions.sqlite").write_bytes(b"not a database " * 100)
    assert vibes.describe_and_embed(lib, RecEmbedder()) == 1
    out = capsys.readouterr().out
    assert env["built"] == 0 and "can't be read" in out and "30 new songs" not in out and not Lock().p.exists()
    assert "0 songs use descriptions" not in out

def test_switching_keeps_the_pilot_timestamp(env, tmp_path, tmp_data, monkeypatch):
    import shortlist
    _lib(tmp_path)
    (tmp_data / "config.json").write_text(json.dumps({"k": 200, "source": "pilot", "at": "2026-10-22T10:12:48", "push_link": True}))
    monkeypatch.setattr(shortlist, "Embedder", RecEmbedder)
    assert vibes.main(["descriptions", "off"]) == 0
    cfg = load_config()
    assert cfg["at"] == "2026-10-22T10:12:48" and cfg["descriptions"] is False and cfg["descriptions_at"]

@pytest.mark.parametrize("exc, code", [(RuntimeError("embedder broke"), 1), (KeyboardInterrupt(), 130)])
def test_a_failed_reembed_leaves_the_switch_unchanged(env, tmp_path, monkeypatch, capsys, exc, code):
    import shortlist
    _lib(tmp_path)
    class Broken:
        def __call__(self, texts): raise exc
    monkeypatch.setattr(shortlist, "Embedder", Broken)
    assert vibes.main(["descriptions", "off"]) == code
    assert load_config()["descriptions"] is True and not Lock().p.exists()
    assert "the switch is unchanged" in capsys.readouterr().out

def test_switching_on_with_an_unreadable_store_changes_nothing(env, tmp_path, tmp_data, monkeypatch, capsys):
    import shortlist
    _lib(tmp_path); save_config({**load_config(), "descriptions": False})
    (tmp_data / "descriptions.sqlite").write_bytes(b"not a database " * 100)
    monkeypatch.setattr(shortlist, "Embedder", RecEmbedder)
    assert vibes.main(["descriptions", "on"]) == 1
    assert load_config()["descriptions"] is False and "can't be read" in capsys.readouterr().out
    save_config({**load_config(), "descriptions": True})
    assert vibes.main(["descriptions", "status"]) == 0
    out = capsys.readouterr().out
    assert "can't be read" in out and "0 songs" not in out

@pytest.mark.parametrize("exc, rc", [(ModelBusy(1, 30.0), 1), (ValueError("bad"), 1), (None, 0)])
def test_keep_awake_is_stopped_after_describing(env, tmp_path, monkeypatch, exc, rc):
    class Awake:
        stopped = waited = 0
        def terminate(self): Awake.stopped += 1
        def wait(self, timeout=None): Awake.waited += 1; return 0
    monkeypatch.setattr(vibes, "_keep_awake", Awake)
    if exc: env["llm"] = DescLLM(fail_on=1, exc=exc)
    assert vibes.describe_and_embed(_lib(tmp_path), RecEmbedder()) == rc and Awake.stopped == Awake.waited == 1
