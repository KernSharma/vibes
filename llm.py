"""MlxLLM (loads lazily, reuses the model) plus the guards the spec requires."""
from __future__ import annotations
import os, pathlib, re, subprocess

MODEL_ID = "mlx-community/gemma-4-31b-it-4bit"
MIN_FREE_GB = 24.0

def _snapshot_dir() -> pathlib.Path | None:
    base = pathlib.Path.home() / ".cache/huggingface/hub" / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots"
    snaps = sorted(base.glob("*")) if base.exists() else []
    return snaps[-1] if snaps else None

def model_available() -> bool:
    d = _snapshot_dir()
    if not d: return False
    shards = list(d.glob("*.safetensors"))
    return bool(shards) and (d / "config.json").exists() and all(p.resolve().exists() for p in shards)

def free_memory_gb(vm_stat_text: str | None = None, memsize: int | None = None) -> float:
    """Room for an 18 GB wired model: hw.memsize - (wired + compressor-occupied). Active pages are
    reclaimable file cache on a desktop Mac and counting them made the guard flap at the threshold."""
    txt = vm_stat_text or subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    if memsize is None:
        memsize = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip())
    m = re.search(r"page size of (\d+)", txt)
    if not m: raise RuntimeError("unexpected vm_stat output")
    page = int(m.group(1))
    used = 0
    for key in ("Pages wired down", "Pages occupied by compressor"):
        m = re.search(rf"{re.escape(key)}:\s+(\d+)", txt)
        used += int(m.group(1)) if m else 0
    return (memsize - used * page) / 2**30

def _processes() -> list[tuple[int, str]]:
    out = subprocess.run(["ps", "-eo", "pid=,command="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if not line: continue
        pid, _, cmd = line.partition(" ")
        if pid.isdigit(): rows.append((int(pid), cmd))
    return rows

# `vibes.py eval` only counts when the row IS the python process, not a shell whose -c string quotes it.
BUSY_RE = re.compile(r"run_measurement\.py|civsim|mlx_lm|^\S*python[\d.]*\s+\S*vibes\.py eval")
BIG_GB = 6.0          # a resident model; nothing else on this Mac goes past ~1.2 GB

class ModelBusy(RuntimeError):
    """Another process holds a model in GPU memory; two at once panicked the Mac on 2026-10-22."""
    def __init__(self, pid: int, gb: float):
        super().__init__(f"another model is resident: pid {pid}, {gb:.0f} GB"); self.pid, self.gb = pid, gb

def _top_text() -> str:
    return subprocess.run(["top", "-l", "1", "-o", "mem", "-n", "10", "-stats", "pid,mem"],
                          capture_output=True, text=True, timeout=20).stdout

_UNIT_GB = {"B": 2**-30, "K": 2**-20, "M": 2**-10, "G": 1.0, "T": 2**10}

def big_processes(top_text: str | None = None, min_gb: float = BIG_GB) -> list[tuple[int, float]]:
    """(pid, GB) of processes whose physical footprint is >= min_gb. Footprint, not ps RSS: MLX's Metal
    buffers are invisible to RSS (a 2 GB array left it at 0.03 GB) but count in top's MEM."""
    txt = top_text if top_text is not None else _top_text()
    out, table = [], False
    for line in txt.splitlines():
        if line.split()[:2] == ["PID", "MEM"]: table = True; continue
        m = table and re.match(r"\s*(\d+)\s+([\d.]+)([BKMGT])[+-]?\s*$", line)
        if m and float(m.group(2)) * _UNIT_GB[m.group(3)] >= min_gb:
            out.append((int(m.group(1)), float(m.group(2)) * _UNIT_GB[m.group(3)]))
    return out

def other_model(big: list[tuple[int, float]] | None = None, self_pid: int | None = None,
                parent_pid: int | None = None) -> tuple[int, float] | None:
    big = big if big is not None else big_processes()
    mine = (self_pid if self_pid is not None else os.getpid(), parent_pid if parent_pid is not None else os.getppid())
    return next(((pid, gb) for pid, gb in big if pid not in mine), None)

def model_busy(rows: list[tuple[int, str]] | None = None, self_pid: int | None = None,
               parent_pid: int | None = None, big: list[tuple[int, float]] | None = None) -> bool:
    """Another model job is alive: any other process with a model-sized footprint, whatever its name
    (civ-sim's bench_throughput.py matched no pattern and panicked the Mac beside us), or one that looks
    like civ-sim, mlx-lm or a `vibes eval` before it has loaded. Only our own pid and parent are ignored;
    `vibes.py inbox` / `vibes.py vibe` never match BUSY_RE (they share the lock instead)."""
    rows = rows if rows is not None else _processes()
    self_pid = self_pid if self_pid is not None else os.getpid()
    parent_pid = parent_pid if parent_pid is not None else os.getppid()
    if other_model(big, self_pid, parent_pid): return True
    return any(pid not in (self_pid, parent_pid) and BUSY_RE.search(cmd) for pid, cmd in rows)

def guard_reason() -> str | None:
    """None if it is safe to load the model, else an error_kind."""
    if not model_available(): return "model_missing"
    if model_busy() or free_memory_gb() < MIN_FREE_GB: return "model_busy"
    return None

class MlxLLM:
    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id; self._m = None; self._tok = None
    def _load(self):
        if self._m is None:
            from mlx_lm import load
            self._m, self._tok = load(self.model_id)
    def complete(self, system, user, *, max_tokens, temperature, seed):
        # re-checked every call: a job that starts after we loaded is invisible to the start-time guard
        other = other_model(big_processes())
        if other: raise ModelBusy(*other)
        self._load()
        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            ids = self._tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            ids = self._tok.apply_chat_template(msgs, add_generation_prompt=True)
        mx.random.seed(seed)
        try:
            return generate(self._m, self._tok, ids, max_tokens=max_tokens, verbose=False,
                            sampler=make_sampler(temp=temperature, top_p=0.95))
        finally:
            _release_scratch(mx)

def _release_scratch(mx) -> None:
    """Hand the Metal buffer cache back after every call. Left alone it grows across calls
    (wired went 21 → 26 GB over 25 eval calls on 2026-10-22) until the GPU pages and a
    90 s call takes 25 min. The weights stay resident; only scratch buffers are freed."""
    try:
        mx.clear_cache()
    except Exception:
        pass
