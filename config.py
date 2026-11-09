# config.py
import json, time
from paths import data_dir
DEFAULTS = {"k": 150, "source": "default", "at": None, "push_link": True, "descriptions": True, "eval_skip_playlists": []}
def load_config() -> dict:
    p = data_dir() / "config.json"
    cfg = dict(DEFAULTS)
    if p.exists():
        try: cfg.update(json.loads(p.read_text()))
        except json.JSONDecodeError: pass
    return cfg
def save_config(cfg: dict, stamp: bool = True) -> None:
    """stamp=False keeps "at", which records when the pilot chose k."""
    if stamp: cfg = {**cfg, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (data_dir() / "config.json").write_text(json.dumps(cfg, indent=1))
