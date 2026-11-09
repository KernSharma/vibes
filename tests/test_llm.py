from llm import model_busy, free_memory_gb, model_available, MODEL_ID

def test_model_busy_matches_civsim_and_mlx_not_self():
    rows = [(1, "/x/.venv/bin/python vibes.py inbox"),
            (2, "/Library/Frameworks/Python.framework/Versions/3.13/Resources/Python.app/Contents/MacOS/Python scripts/run_measurement.py")]
    assert model_busy(rows, self_pid=1, parent_pid=0) is True
    assert model_busy([(1, "/x/.venv/bin/python vibes.py inbox")], self_pid=1, parent_pid=0) is False
    assert model_busy([(3, "python -m mlx_lm.generate")], self_pid=1, parent_pid=0) is True
    assert model_busy([(7, "python civsim/run.py")], self_pid=1, parent_pid=7) is False   # our parent

def test_model_busy_only_ignores_own_pid_and_parent_and_counts_eval():
    assert model_busy([(9, "/x/.venv/bin/python vibes.py eval --limit 2")], self_pid=1, parent_pid=0) is True
    assert model_busy([(1, "/x/.venv/bin/python vibes.py eval")], self_pid=1, parent_pid=0) is False      # ourselves
    assert model_busy([(9, "/x/.venv/bin/python vibes.py inbox")], self_pid=1, parent_pid=0) is False     # shares the lock instead
    assert model_busy([(9, "/x/.venv/bin/python vibes.py vibe late drive")], self_pid=1, parent_pid=0) is False
    # a shell wrapper whose -c string mentions the eval is not the eval
    assert model_busy([(9, "/bin/zsh -c cd ~/projects/vibes && .venv/bin/python vibes.py eval --pilot | tail")], self_pid=1, parent_pid=0) is False
    assert model_busy([(9, "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 /Users/k/projects/vibes/vibes.py eval")], self_pid=1, parent_pid=0) is True

TOP = ("Processes: 613 total, 3 running, 610 sleeping, 3566 threads\n\n2026/10/22 14:58:05\n"
       "MemRegions: 491767 total, 11G resident, 1059M private, 5490M shared.\n"
       "PhysMem: 28G used (3419M wired, 0B compressor), 19G unused.\n\n"
       "PID   MEM  \n70608 37G+ \n56151 19G  \n589   1165M\n12    512K \n")

def test_big_processes_reads_footprints_below_the_top_header():
    from llm import big_processes
    assert big_processes(TOP) == [(70608, 37.0), (56151, 19.0)]

def test_model_busy_sees_a_resident_model_whatever_its_name():
    # 2026-10-22 12:44 GPU panic: civ-sim's bench_throughput.py held 37 GB and matched no name pattern
    bench = [(70608, ".venv/bin/python scripts/bench_throughput.py --model mlx-community/gemma-4-31b-it-4bit")]
    assert model_busy(bench, self_pid=1, parent_pid=0, big=[(70608, 37.0)]) is True
    assert model_busy([], self_pid=1, parent_pid=0, big=[(1, 19.0)]) is False          # our own model

def test_complete_refuses_while_another_model_is_resident(monkeypatch):
    import llm, os, pytest
    monkeypatch.setattr(llm, "big_processes", lambda: [(os.getpid(), 19.0), (70608, 37.0)])
    m = llm.MlxLLM(); m._load = lambda: (_ for _ in ()).throw(AssertionError("must not load"))
    with pytest.raises(llm.ModelBusy, match="70608"):
        m.complete("s", "u", max_tokens=1, temperature=0, seed=0)

def test_free_memory_rejects_unexpected_vm_stat():
    import pytest
    with pytest.raises(RuntimeError, match="unexpected vm_stat output"):
        free_memory_gb("not vm_stat at all", memsize=1)

def test_free_memory_is_room_for_a_wired_model():
    txt = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
           "Pages free:   100000.\nPages active:  200000.\nPages inactive:   50000.\n"
           "Pages speculative:  10000.\nPages wired down: 300000.\n"
           "Pages occupied by compressor: 100000.\n")
    memsize = 48 * 2**30
    expected = (memsize - (300000 + 100000) * 16384) / 2**30          # active pages are reclaimable
    assert abs(free_memory_gb(txt, memsize=memsize) - expected) < 1e-6

def test_model_available_checks_safetensors(tmp_path, monkeypatch):
    assert MODEL_ID == "mlx-community/gemma-4-31b-it-4bit"
    monkeypatch.setattr("llm._snapshot_dir", lambda: tmp_path)
    assert model_available() is False
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"x")
    (tmp_path / "config.json").write_text("{}")
    assert model_available() is True


def test_release_scratch_clears_mlx_cache_and_tolerates_failure():
    from llm import _release_scratch
    class MX:
        cleared = 0
        def clear_cache(self): MX.cleared += 1
    _release_scratch(MX()); assert MX.cleared == 1
    class Broken:
        def clear_cache(self): raise RuntimeError("no metal")
    _release_scratch(Broken())                       # must not raise

def test_complete_releases_scratch_even_when_generate_fails(monkeypatch):
    import llm, sys, types
    calls = []
    fake_mx = types.SimpleNamespace(random=types.SimpleNamespace(seed=lambda s: None), clear_cache=lambda: calls.append("clear"))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx); monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx))
    def boom(*a, **k): raise RuntimeError("gen failed")
    monkeypatch.setitem(sys.modules, "mlx_lm", types.SimpleNamespace(generate=boom, load=None))
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", types.SimpleNamespace(make_sampler=lambda **k: None))
    m = llm.MlxLLM(); m._m = object(); m._tok = types.SimpleNamespace(apply_chat_template=lambda *a, **k: [1])
    import pytest
    with pytest.raises(RuntimeError, match="gen failed"): m.complete("s", "u", max_tokens=1, temperature=0, seed=0)
    assert calls == ["clear"]
