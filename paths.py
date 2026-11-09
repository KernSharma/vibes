import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parent
def data_dir() -> pathlib.Path:
    d = pathlib.Path(os.environ.get("VIBES_DATA", ROOT / "data"))
    d.mkdir(parents=True, exist_ok=True)
    try: os.chmod(d, 0o700)
    except OSError: pass
    return d
LOG_DIR = pathlib.Path.home() / "Library" / "Logs" / "vibes"
IG_DIR = pathlib.Path.home() / "projects" / "ig-to-spotify" / "data"
