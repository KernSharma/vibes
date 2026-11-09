import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest

@pytest.fixture(autouse=True)
def no_real_top(monkeypatch):
    """Footprint checks read `top`; tests must not depend on what else is running on the Mac."""
    monkeypatch.setattr("llm._top_text", lambda: "")

@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    """Point every module's DATA dir at a temp dir."""
    d = tmp_path / "data"; d.mkdir()
    monkeypatch.setenv("VIBES_DATA", str(d))
    return d
