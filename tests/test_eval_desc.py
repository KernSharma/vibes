import json, re
import evaluate, eval_desc, describe
from config import load_config
from describe import DescStore
from models import FakeLLM
from picker import prompt_hash
from test_evaluate import _lib, E, Rerank

P = evaluate.PRIMARY

class DescLLM:
    """A description per song for describe prompts; one pick for picker prompts."""
    def __init__(self): self.calls = []
    def complete(self, system, user, **kw):
        self.calls.append(system)
        if system == describe.SYSTEM:
            n = len(re.findall(r"(?m)^\d+\. ", user.split("Songs:\n", 1)[1]))
            return json.dumps({"d": [{"n": i, "basis": "song", "desc": f"Zebrafog {i}"} for i in range(1, n + 1)]})
        return '{"title": "t", "picks": [{"n": 1, "why": ""}]}'

def test_verdict_lines_follow_the_ci_bounds():
    assert eval_desc.verdict([0.1, 0.2, 0.15])[0] == "help"
    assert eval_desc.verdict([-0.1, -0.2, -0.15])[0] == "hurt"
    line = eval_desc.verdict_line("H1", [0.1, -0.1, 0.0])
    assert "no demonstrated effect" in line and "this is not evidence of no effect" in line

def test_plain_card_arm_is_due_only_when_h1_is_not_help_and_h2_is_help():
    rec = lambda g, r: {"pid": "p", f"{P}/gemma": g, f"{P}/shortlist_recall": r}
    base = [rec(0.2, 0.2)] * 5
    assert eval_desc.arm_due(base, [rec(0.2, 0.4)] * 5)
    assert not eval_desc.arm_due(base, [rec(0.4, 0.4)] * 5)
    assert not eval_desc.arm_due(base, [rec(0.2, 0.2)] * 5)

def test_a_fake_run_writes_an_anonymised_report_and_leaves_config_alone(tmp_data, tmp_path, monkeypatch):
    lib = _lib(tmp_path); monkeypatch.setattr(eval_desc, "ROOT", tmp_path); before = load_config()
    assert eval_desc.run(lib, E(), DescLLM(), "fake", 3, 0, Rerank(), len, fake=True) == 0
    text = (tmp_path / "docs" / "eval-descriptions-fake.md").read_text()
    assert "**H1 · gemma+desc − gemma, precision@n:" in text and "**H2 · shortlist recall@" in text
    for secret in ["Night drive", "Aux", "Zebrafog"] + [t.name for t in lib.tracks.values() if len(t.name) > 2]:
        assert secret not in text, secret
    assert load_config() == before and not (tmp_data / "pilot.json").exists()
    assert (tmp_path / "docs" / "eval-descriptions-fake.png").exists() and not (tmp_path / "docs" / "eval-descriptions.md").exists()
    assert DescStore().runtime_s() >= 0 and DescStore().get("first_row_at")

def test_a_library_change_stops_the_run(tmp_data, tmp_path, monkeypatch, capsys):
    lib = _lib(tmp_path); monkeypatch.setattr(eval_desc, "ROOT", tmp_path)
    assert eval_desc.run(lib, E(), DescLLM(), "fake", 3, 1, Rerank(), len, fake=True) == 0
    lib.members[evaluate.eligible_playlists(lib)[0]].pop()
    assert eval_desc.run(lib, E(), DescLLM(), "fake", 3, 1, Rerank(), len, fake=True) == 1
    assert "library changed" in capsys.readouterr().out

def test_a_real_run_needs_the_cached_baseline(tmp_data, tmp_path):
    lib = _lib(tmp_path); pids = evaluate.eligible_playlists(lib); k = int(load_config()["k"])
    assert "no cached" in eval_desc.drift_reason(lib, DescStore(), "m", k, pids, 3, embedder=E())
    evaluate.run_reconstruction(lib, E(), FakeLLM(['{"title": "t", "picks": [{"n": 1, "why": ""}]}'] * 6), "m", 3, 0, modes=(P,))
    assert eval_desc.drift_reason(lib, DescStore(), "m", k, pids, 3, embedder=E()) is None

def test_drift_anchors_to_the_cached_random_rows_even_when_n_equals_size(tmp_data, tmp_path):
    lib = _lib(tmp_path); pids = evaluate.eligible_playlists(lib); k = int(load_config()["k"])
    evaluate.run_reconstruction(lib, E(), FakeLLM(['{"title": "t", "picks": [{"n": 1, "why": ""}]}'] * 6), "m", 3, 0, modes=(P,))
    nd = next(p for p in pids if lib.playlists[p][0] == "Night drive")
    lib.members[nd] = sorted(lib.tracks)[6:18]                 # same 12-song size (n = size), different songs
    assert "no longer reproduces" in eval_desc.drift_reason(lib, DescStore(), "m", k, pids, 3, embedder=E())

import os

def test_descriptions_flag_takes_the_lock_and_guards_first(tmp_data, tmp_path, monkeypatch, capsys):
    import inbox, llm as llm_mod
    _lib(tmp_path); monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(eval_desc, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")))
    held = inbox.Lock(); assert held.acquire()
    assert evaluate.main(["--descriptions"]) == 3 and "busy" in capsys.readouterr().out
    held.release()
    monkeypatch.setattr(llm_mod, "guard_reason", lambda: "model_busy")
    assert evaluate.main(["--descriptions"]) == 3 and inbox.Lock().acquire()

def test_descriptions_run_is_offline_and_stops_resumably_when_another_model_appears(tmp_data, tmp_path, monkeypatch):
    import llm as llm_mod, spotify_client
    _lib(tmp_path); monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(llm_mod, "guard_reason", lambda: None)
    monkeypatch.setattr(llm_mod, "MlxLLM", lambda: object())
    monkeypatch.setattr(spotify_client, "SpotipyClient", lambda: object())
    monkeypatch.setattr(eval_desc, "make_tokenizer", lambda: None)
    def busy(*a, **k): raise llm_mod.ModelBusy(70608, 37.0)
    monkeypatch.setattr(eval_desc, "run", busy)
    assert evaluate.main(["--descriptions"]) == 3 and os.environ["HF_HUB_OFFLINE"] == "1"

def test_fake_descriptions_smoke_run_writes_only_the_fake_report(tmp_data, tmp_path, monkeypatch):
    import shortlist
    lib = _lib(tmp_path); monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(shortlist, "Embedder", E); monkeypatch.setattr(shortlist, "Reranker", Rerank)
    monkeypatch.setattr(eval_desc, "ROOT", tmp_path)
    assert evaluate.main(["--descriptions", "--fake", "--limit", "1"]) == 0
    assert (tmp_path / "docs" / "eval-descriptions-fake.md").exists() and not (tmp_path / "docs" / "eval-descriptions.md").exists()
    assert len(DescStore().rows("fake")) == len(lib.tracks) == 18      # only playlist songs are indexed without likes

import signal, pytest

def test_descriptions_run_turns_sigterm_into_a_clean_exit(tmp_data, tmp_path, monkeypatch):
    import shortlist
    _lib(tmp_path); monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(shortlist, "Embedder", E); monkeypatch.setattr(shortlist, "Reranker", Rerank)
    def run(*a, **k): signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)      # what the charger runner's TERM does
    monkeypatch.setattr(eval_desc, "run", run)
    old = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(SystemExit) as e: evaluate.main(["--descriptions", "--fake", "--limit", "1"])
    finally:
        signal.signal(signal.SIGTERM, old)
    assert e.value.code == 143

def test_an_interrupted_run_still_records_its_segment(tmp_data, tmp_path, monkeypatch):
    class Stopped:
        def complete(self, *a, **k): raise SystemExit(143)
    lib = _lib(tmp_path); monkeypatch.setattr(eval_desc, "ROOT", tmp_path)
    with pytest.raises(SystemExit): eval_desc.run(lib, E(), Stopped(), "fake", 3, 1, Rerank(), len, fake=True)
    assert DescStore().conn.execute("SELECT count(*) FROM meta WHERE key LIKE 'segment:%'").fetchone()[0] == 1

def test_report_gives_gemma_top_up_and_fallback_counts(tmp_data, tmp_path, monkeypatch):
    lib = _lib(tmp_path); monkeypatch.setattr(eval_desc, "ROOT", tmp_path)
    eval_desc.run(lib, E(), DescLLM(), "fake", 3, 0, Rerank(), len, fake=True)
    text = (tmp_path / "docs" / "eval-descriptions-fake.md").read_text()
    assert "Gemma top-up without descriptions:" in text and "Gemma top-up with descriptions:" in text

def test_a_fake_run_refuses_to_touch_the_real_data_folder(tmp_data, tmp_path, monkeypatch, capsys):
    lib = _lib(tmp_path); monkeypatch.delenv("VIBES_DATA")
    assert eval_desc.run(lib, E(), DescLLM(), "fake", 3, 1, Rerank(), len, fake=True) == 2
    assert "VIBES_DATA" in capsys.readouterr().out
