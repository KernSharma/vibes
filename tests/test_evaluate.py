import json, random
import numpy as np
import evaluate
from models import FakeLLM, FakeSpotify, Track
from library import refresh, load_library
from evaluate import eligible_playlists, is_default_name, holdout_cards, precision_at_n, oracle_at_n, bootstrap_ci, max_jaccard, EvalDB, cache_key, run_discovery

def test_default_name_regexes(tmp_data):
    for n in ["My playlist #19", "New Playlist", ".", "#1", "Podcasts", "  "]:
        assert is_default_name(n), n
    for n in ["Night drive", "Aux", "bnVqYWJlcw==", "Songs for the bus"]:
        assert not is_default_name(n), n

def test_owner_skip_list_comes_from_the_private_config(tmp_data):
    from config import load_config, save_config
    assert not is_default_name("Shared feed")
    save_config({**load_config(), "eval_skip_playlists": ["Shared feed"]})
    assert is_default_name("Shared feed") and is_default_name("  Shared feed ") and not is_default_name("Shared")

def test_no_owner_playlist_names_in_the_code():
    assert evaluate.DEFAULT_EXACT == {"Podcasts"}

def _lib(tmp_path, liked=False):
    sp = FakeSpotify()
    ts = [Track(f"spotify:track:{i}", f"S{i}", [(f"a{i%3}", f"A{i%3}")], "al", 2020, 1, 1) for i in range(30)]
    if liked:
        for t in ts: sp.catalog[t.uri] = t; sp.liked.append((t, "2024-01-01T00:00:00Z"))
    sp.add_playlist("Night drive", [(t, "x") for t in ts[:12]])
    sp.add_playlist("Aux", [(t, "x") for t in ts[6:18]])
    sp.add_playlist("My playlist #3", [(t, "x") for t in ts[:12]])
    sp.add_playlist("vibe: Sad", [(t, "x") for t in ts[:12]])
    sp.add_playlist("tiny", [(t, "x") for t in ts[:3]])
    refresh(sp, ig_dir=tmp_path); return load_library()

def test_eligible_excludes_defaults_vibe_and_small(tmp_data, tmp_path):
    lib = _lib(tmp_path)
    names = sorted(lib.playlists[p][0] for p in eligible_playlists(lib))
    assert names == ["Aux", "Night drive"]

def test_holdout_modes(tmp_data, tmp_path):
    lib = _lib(tmp_path); pid = next(p for p in lib.playlists if lib.playlists[p][0] == "Night drive")
    uris, texts = holdout_cards(lib, pid, mode="metadata-only")
    assert all("in:" not in t for t in texts)
    uris, texts = holdout_cards(lib, pid, mode="as-deployed")
    assert all("Night drive" not in t for t in texts) and any("Aux" in t for t in texts)
    assert all("vibe: Sad" not in t for t in texts)                      # vibe playlists never in cards
    uris, texts = holdout_cards(lib, pid, mode="none")
    assert any("Night drive" in t for t in texts)

def test_metrics_and_bootstrap():
    assert precision_at_n(["a", "b", "c"], {"a", "c", "z"}) == 2 / 3
    assert oracle_at_n(topk=["a", "b", "x", "y"], playlist={"a", "b", "c"}, n=3) == 2 / 3
    lo, hi = bootstrap_ci([0.5, 0.5, 0.5, 0.5], seed=0); assert lo == hi == 0.5
    assert max_jaccard({"a", "b"}, [{"a", "b", "c"}, {"z"}]) == 2 / 3

def test_cache_key_and_db(tmp_data):
    k1 = cache_key("gemma", "p1", 0, "m", "h", 1, "metadata-only", 150)
    assert k1 != cache_key("gemma", "p1", 0, "m", "h", 1, "metadata-only", 100)
    db = EvalDB(); db.put(k1, {"hits": 3, "n": 10}); assert db.get(k1)["hits"] == 3 and db.get("nope") is None

class E:
    def __call__(self, texts): return np.array([[1.0, (len(t) % 7) / 7] for t in texts], dtype=np.float32)

def test_discovery_samples_from_full_library_eligibility_deterministically(tmp_data, tmp_path):
    lib = _lib(tmp_path, liked=True)                         # 30 liked → 6 hidden per seed; hiding can shrink playlists
    elig = eligible_playlists(lib); assert len(elig) == 2
    llm = FakeLLM(["garbage"] * 60)                           # pick: 2 tries per playlist; discover: 1 → fallback picks, no finds
    out = run_discovery(lib, E(), llm, FakeSpotify(), "fake", hiding_seeds=3, limit=0)
    assert {r["pid"] for r in out} <= set(elig)
    for hs in range(3):
        got = [r["pid"] for r in out if r["hiding_seed"] == hs]
        assert got == random.Random(hs).sample(elig, min(10, len(elig)))       # fresh Random, independent of hiding
    again = run_discovery(lib, E(), FakeLLM(["garbage"] * 60), FakeSpotify(), "fake", hiding_seeds=3, limit=0)
    assert [r["pid"] for r in again] == [r["pid"] for r in out]

def test_eval_main_takes_the_lock_and_guards_before_timing_the_model(tmp_data, tmp_path, monkeypatch, capsys):
    import inbox, llm as llm_mod
    _lib(tmp_path)
    monkeypatch.setattr(evaluate, "run_pilot", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")))
    held = inbox.Lock(); assert held.acquire()
    assert evaluate.main(["--pilot", "--time-model"]) == 3 and "busy" in capsys.readouterr().out
    held.release()
    monkeypatch.setattr(llm_mod, "guard_reason", lambda: "model_missing")
    assert evaluate.main(["--pilot", "--time-model"]) == 3 and "model_missing" in capsys.readouterr().out
    assert evaluate.main(["--limit", "1"]) == 3                                    # reconstruction path guarded too
    assert inbox.Lock().acquire()                                                  # lock released after refusal

def test_eval_stops_cleanly_and_frees_the_lock_when_another_model_appears(tmp_data, tmp_path, monkeypatch, capsys):
    import inbox, llm as llm_mod, spotify_client
    _lib(tmp_path)
    monkeypatch.setattr(llm_mod, "guard_reason", lambda: None)
    monkeypatch.setattr(llm_mod, "MlxLLM", lambda: object())
    monkeypatch.setattr(spotify_client, "SpotipyClient", lambda: object())
    def appears(*a, **k): raise llm_mod.ModelBusy(70608, 37.0)
    monkeypatch.setattr(evaluate, "run_reconstruction", appears)
    assert evaluate.main(["--limit", "1"]) == 3
    out = capsys.readouterr().out
    assert "70608" in out and "resume" in out
    assert inbox.Lock().acquire()

def test_eval_model_calls_keep_the_lock_fresh_past_the_two_hour_rule(tmp_data):
    import inbox, os, time
    lock = inbox.Lock(); assert lock.acquire()
    three_h_ago = time.time() - 3 * 3600; os.utime(lock.p, (three_h_ago, three_h_ago))
    llm = evaluate.LockTouchingLLM(type("L", (), {"complete": lambda s, *a, **k: "{}"})(), lock)
    llm.complete("s", "u", max_tokens=1, temperature=0, seed=0)
    assert time.time() - lock.p.stat().st_mtime < 60
    assert inbox.Lock().acquire() is False                 # the poller cannot take a long eval's lock

def test_eval_main_hands_the_lock_touching_llm_to_the_run(tmp_data, tmp_path, monkeypatch):
    import llm as llm_mod, spotify_client
    _lib(tmp_path)
    monkeypatch.setattr(llm_mod, "guard_reason", lambda: None)
    monkeypatch.setattr(llm_mod, "MlxLLM", lambda: object())
    monkeypatch.setattr(spotify_client, "SpotipyClient", lambda: object())
    seen = []
    def recon(lib, emb, llm, *a, **k): seen.append(llm); raise llm_mod.ModelBusy(1, 7.0)
    monkeypatch.setattr(evaluate, "run_reconstruction", recon)
    evaluate.main(["--limit", "1"])
    assert isinstance(seen[0], evaluate.LockTouchingLLM)

def test_discovery_baseline_searches_only_artists_gemma_may_propose(tmp_data):
    sp = FakeSpotify(); asked = []
    sp.artist_tracks = lambda aid, name: (asked.append((aid, name)), [Track(f"spotify:track:new-{aid}", "N", [(aid, name)], "al", 2020, 1, 1)])[1]
    picks = [Track(f"spotify:track:{i}", f"S{i}", [(a, a.upper())], "al", 2020, 1, 1) for i, a in enumerate(["a0", "a0", "a1"])]
    assert evaluate.same_artist_search(picks, sp, visible=set()) == ["spotify:track:new-a1"]
    assert asked == [("a1", "A1")]                                  # a0 repeats, so gemma's proposer may not use it

def test_discovery_baseline_is_empty_when_every_picked_artist_repeats(tmp_data, tmp_path):
    lib = _lib(tmp_path, liked=True)                                # 3 artists across 16 picks: all repeat
    sp = FakeSpotify(); asked = []
    sp.artist_tracks = lambda aid, name: (asked.append(aid), [])[1]
    out = run_discovery(lib, E(), FakeLLM(["garbage"] * 60), sp, "fake", hiding_seeds=1, limit=1)
    assert asked == [] and out[0]["base_n"] == 0

def test_discovery_report_pairs_by_playlist_and_counts_empty_runs_as_zero(tmp_data, tmp_path, monkeypatch):
    lib = _lib(tmp_path); monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    row = lambda pid, hs, g, gn, b, bn: {"pid": pid, "hiding_seed": hs, "hidden": 6, "frac_hidden": 0.2,
                                         "gemma_hits": g, "gemma_n": gn, "base_hits": b, "base_n": bn}
    disc = [row("A", 0, 2, 10, 1, 10), row("A", 1, 0, 0, 1, 10), row("B", 0, 3, 10, 0, 0)]
    text = evaluate.write_report(lib, None, [], disc, "fake", 0).read_text()
    assert "over 2 playlists" in text
    assert "| gemma new finds | 2.00 |" in text and "| same-artist-search | 0.50 |" in text
    assert "| gemma − same-artist-search (paired by playlist) | +1.50 |" in text

class Rerank:
    """Fake cross-encoder: scores Night drive's songs (S0..S11) above the rest."""
    def __call__(self, query, texts): return np.array([1.0 if int(t.split(" — ")[0][1:]) < 12 else 0.0 for t in texts])

def test_reconstruction_runs_gemma_only_on_the_leak_free_holdout(tmp_data, tmp_path):
    lib = _lib(tmp_path); llm = FakeLLM(["garbage"] * 12)           # garbage: pick tries twice per seed
    r = evaluate.run_reconstruction(lib, E(), llm, "fake", seeds=3, limit=1)[0]
    assert "metadata-only/gemma" in r and "as-deployed/gemma" not in r
    assert len(llm.calls) == 6

def test_rerank_condition_takes_the_reranker_top_n_from_the_shortlist(tmp_data, tmp_path):
    lib = _lib(tmp_path); nd = next(p for p in lib.playlists if lib.playlists[p][0] == "Night drive")
    recon = evaluate.run_reconstruction(lib, E(), FakeLLM(["garbage"] * 12), "fake", seeds=3, limit=0, reranker=Rerank())
    r = next(x for x in recon if x["pid"] == nd)
    assert r["metadata-only/rerank"] == 1.0 and r["as-deployed/rerank"] == 1.0

def test_missing_field_cue_takes_cards_with_no_playlists_and_no_liked_date_first(tmp_data, tmp_path):
    lib = _lib(tmp_path); aux = next(p for p in lib.playlists if lib.playlists[p][0] == "Aux")
    topk = [f"spotify:track:{i}" for i in range(17, -1, -1)]       # every library track, in this rank order
    got = evaluate.missing_field_cue(lib, aux, topk, n=8)
    assert got == [f"spotify:track:{i}" for i in (17, 16, 15, 14, 13, 12, 11, 10)]   # 12..17 are only in Aux

def test_report_adds_rerank_and_cue_and_leaves_gemma_out_of_the_leaky_holdout(tmp_data, tmp_path, monkeypatch):
    lib = _lib(tmp_path); monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    recon = evaluate.run_reconstruction(lib, E(), FakeLLM(["garbage"] * 12), "fake", seeds=3, limit=0, reranker=Rerank())
    text = evaluate.write_report(lib, None, recon, [], "fake", 0).read_text()
    meta, rest = text.split("### Hold-out: as-deployed"); asd = rest.split("### Per playlist")[0]
    assert "| rerank |" in meta and "| gemma − rerank (paired) |" in meta and "| oracle − embed (paired) |" in meta
    assert "Gemma vs embed, per playlist:" in meta and " wins, " in meta
    assert "| gemma |" not in asd and "| missing-field cue |" in asd and "Gemma is not run in this mode" in asd

def test_reconstruction_records_and_reports_how_often_gemma_was_topped_up(tmp_data, tmp_path, monkeypatch):
    lib = _lib(tmp_path)
    two = '{"title": "t", "picks": [{"n": 1, "why": ""}, {"n": 2, "why": ""}]}'      # 2 usable picks of n
    recon = evaluate.run_reconstruction(lib, E(), FakeLLM([two] * 6), "fake", seeds=3, limit=1)
    r = recon[0]
    assert (r["metadata-only/gemma_topped"], r["metadata-only/gemma_fallbacks"], r["metadata-only/gemma_recorded"]) == (3 * (r["n"] - 2), 0, 3)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    text = evaluate.write_report(lib, None, recon, [], "fake", 0).read_text()
    assert f"{(r['n'] - 2) / r['n']:.1%} of picked songs" in text

def test_a_discovery_failure_still_writes_the_reconstruction_report(tmp_data, tmp_path, monkeypatch, capsys):
    import llm as llm_mod, spotify_client
    _lib(tmp_path)
    monkeypatch.setattr(llm_mod, "guard_reason", lambda: None)
    monkeypatch.setattr(llm_mod, "MlxLLM", lambda: object())
    monkeypatch.setattr(spotify_client, "SpotipyClient", lambda: object())
    monkeypatch.setattr(evaluate, "run_reconstruction", lambda *a, **k: [])
    class Forbidden(Exception): http_status = 403
    def boom(*a, **k): raise Forbidden("GET /artists/x/top-tracks")
    monkeypatch.setattr(evaluate, "run_discovery", boom)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    assert evaluate.main(["--limit", "1"]) == 1
    assert "Discovery — not run (Forbidden 403)" in (tmp_path / "docs" / "eval-report.md").read_text()
    assert "discovery failed" in capsys.readouterr().out

def test_a_network_timeout_in_discovery_writes_the_report_and_exits_resumable(tmp_data, tmp_path, monkeypatch, capsys):
    import llm as llm_mod, spotify_client, requests
    _lib(tmp_path)
    monkeypatch.setattr(llm_mod, "guard_reason", lambda: None)
    monkeypatch.setattr(llm_mod, "MlxLLM", lambda: object())
    monkeypatch.setattr(spotify_client, "SpotipyClient", lambda: object())
    monkeypatch.setattr(evaluate, "run_reconstruction", lambda *a, **k: [])
    def timeout(*a, **k): raise requests.exceptions.ReadTimeout("api.spotify.com read timed out")   # Oct 24 04:09
    monkeypatch.setattr(evaluate, "run_discovery", timeout)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    assert evaluate.main(["--limit", "1"]) == 3                 # the runner retries exit 3; finished runs are cached
    assert "Discovery — not run (ReadTimeout)" in (tmp_path / "docs" / "eval-report.md").read_text()
    assert "resume" in capsys.readouterr().out

def _descs(lib, word="calm"):
    return {u: ("song", f"{word} {i}") for i, u in enumerate(sorted(lib.tracks))}

def _keys():
    return {k for (k,) in EvalDB().conn.execute("SELECT key FROM results")}

def test_cards_carry_descriptions_only_when_given(tmp_data, tmp_path):
    lib = _lib(tmp_path); u = sorted(lib.tracks)[0]
    plain = dict(zip(*holdout_cards(lib, None, "metadata-only")))
    desc = dict(zip(*holdout_cards(lib, None, "metadata-only", {u: ("song", "calm piano")})))
    assert "sound:" not in " ".join(plain.values()) and desc[u] == plain[u] + " · sound: calm piano"

def test_description_runs_have_their_own_cache_keys(tmp_data, tmp_path):
    lib = _lib(tmp_path)
    evaluate.run_reconstruction(lib, E(), FakeLLM(["garbage"] * 6), "fake", seeds=3, limit=1, modes=("metadata-only",))
    plain = _keys()
    r = evaluate.run_reconstruction(lib, E(), FakeLLM(["garbage"] * 6), "fake", seeds=3, limit=1, descriptions=_descs(lib))[0]
    with_desc = _keys() - plain
    assert len(plain) == len(with_desc) == 6 and not (plain & with_desc)        # 3 random + 3 gemma each
    assert "as-deployed/embed" not in r and r["metadata-only/described"] == 1.0
    evaluate.run_reconstruction(lib, E(), FakeLLM(["garbage"] * 6), "fake", seeds=3, limit=1, descriptions=_descs(lib, "loud"))
    assert len(_keys()) == 18                                                    # changed descriptions: new keys

def test_plaincards_arm_gives_the_picker_plain_cards_from_the_description_shortlist(tmp_data, tmp_path):
    lib = _lib(tmp_path); llm = FakeLLM(["garbage"] * 6)
    r = evaluate.run_reconstruction(lib, E(), llm, "fake", seeds=3, limit=1, descriptions=_descs(lib), picker_plain=True)[0]
    assert "metadata-only/gemma-plaincards" in r and "metadata-only/gemma" not in r and "metadata-only/random-shortlist" not in r
    assert len(llm.calls) == 6 and all("sound:" not in c["user"] for c in llm.calls)

def test_prompt_tokens_count_the_seed0_picker_prompt(tmp_data, tmp_path):
    lib = _lib(tmp_path)
    plain = evaluate.run_reconstruction(lib, E(), FakeLLM(["garbage"] * 6), "fake", 3, 1, modes=("metadata-only",), tokenizer=len)[0]
    desc = evaluate.run_reconstruction(lib, E(), FakeLLM(["garbage"] * 6), "fake", 3, 1, descriptions=_descs(lib), tokenizer=len)[0]
    assert desc["prompt_tokens"] > plain["prompt_tokens"] > 0

def test_recall_grid_is_pure(tmp_data, tmp_path):
    from config import load_config
    lib = _lib(tmp_path); before = load_config()
    grid = evaluate.recall_grid(lib, E())
    assert set(grid) == set(evaluate.K_GRID) and len(grid[200]) == 2
    assert evaluate.recall_grid(lib, E(), _descs(lib), limit=1)[200] != [] and load_config() == before
    assert not (tmp_data / "pilot.json").exists() and not (tmp_data / "config.json").exists()
