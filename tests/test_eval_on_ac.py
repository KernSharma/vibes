"""scripts/eval_on_ac.sh against a fake `pmset` and a fake eval. A 20 W phone charger reports
"AC Power" but cannot feed the GPU, so the battery drains while it says charging (Oct 23)."""
import os, signal, subprocess, time
from pathlib import Path
from paths import ROOT

SCRIPT = ROOT / "scripts" / "eval_on_ac.sh"

FAKE_PMSET = """#!/bin/bash
w=$(cat "$FAKE_STATE/watts")
if [ "$2" = batt ]; then
  if [ "$w" -gt 0 ]; then echo "Now drawing from 'AC Power'"; else echo "Now drawing from 'Battery Power'"; fi
  echo " -InternalBattery-0 (id=1)	7%; charging; present: true"
elif [ "$w" -gt 0 ]; then
  printf ' Wattage = %sW\\n Adapter Name = %sW USB-C Power Adapter\\n' "$w" "$w"
else
  echo "No adapter attached."
fi
"""

FAKE_EVAL = """#!/bin/bash
trap 'echo stopped >> "$FAKE_STATE/events"; exit 143' TERM
echo started >> "$FAKE_STATE/events"
for _ in $(seq 1 $(cat "$FAKE_STATE/eval_s")); do sleep 0.1; done
"""

def _exe(path: Path, text: str):
    path.write_text(text); path.chmod(0o755)

def start(tmp_path, watts, eval_s=0):
    bin_ = tmp_path / "bin"; bin_.mkdir()
    _exe(bin_ / "pmset", FAKE_PMSET)
    _exe(bin_ / "caffeinate", "#!/bin/bash\nexit 0\n")
    _exe(tmp_path / "fake_eval", FAKE_EVAL)
    (tmp_path / "watts").write_text(str(watts)); (tmp_path / "eval_s").write_text(str(eval_s))
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", FAKE_STATE=str(tmp_path),
               VIBES_EVAL_LOG=str(tmp_path / "eval.log"), VIBES_EVAL_CMD=str(tmp_path / "fake_eval"),
               VIBES_POLL_S="0.1", VIBES_GRACE_S="0.3", VIBES_RETRY_S="0.1")
    return subprocess.Popen(["bash", str(SCRIPT)], env=env, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def events(tmp_path):
    f = tmp_path / "events"
    return f.read_text().split() if f.exists() else []

def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond(): return True
        time.sleep(0.05)
    return False

def stop(proc):
    if proc.poll() is None: os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()

def test_weak_charger_never_starts_the_eval(tmp_path):
    proc = start(tmp_path, watts=20)
    log = tmp_path / "eval.log"
    try:
        assert wait_for(lambda: log.exists() and "20 W" in log.read_text())      # slow to start under a busy suite
        assert not wait_for(lambda: "started" in events(tmp_path), timeout=1.5)
    finally:
        stop(proc)

def test_strong_charger_runs_the_eval_to_completion(tmp_path):
    proc = start(tmp_path, watts=96)
    try:
        assert proc.wait(timeout=5) == 0
        assert events(tmp_path) == ["started"]
        assert "eval complete" in (tmp_path / "eval.log").read_text()
    finally:
        stop(proc)

def test_swapping_to_a_weak_charger_stops_the_eval(tmp_path):
    proc = start(tmp_path, watts=96, eval_s=100)
    try:
        assert wait_for(lambda: "started" in events(tmp_path))
        (tmp_path / "watts").write_text("20")
        assert wait_for(lambda: "stopped" in events(tmp_path))
        assert proc.poll() is None                     # runner keeps waiting for a proper charger
    finally:
        stop(proc)
