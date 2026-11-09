# tests/test_no_shell.py
import pathlib, re
def test_request_path_never_shells_out():
    for f in ("pipeline.py", "picker.py", "discover.py", "builder.py", "ledger.py"):
        src = pathlib.Path(__file__).resolve().parents[1].joinpath(f).read_text()
        assert not re.search(r"\bsubprocess\b|os\.system|os\.popen", src), f
