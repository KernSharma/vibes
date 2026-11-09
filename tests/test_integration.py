"""vibes "x" end-to-end with fakes: enqueue → drain own id → playlist → printed URL."""
import json
import numpy as np
from models import FakeLLM, FakeSpotify, Track
from library import refresh, load_library
from ledger import Ledger
from pipeline import Services
from vibes import drain

class E:
    def __call__(self, texts): return np.array([[1.0, (hash(t) % 5) / 5] for t in texts], dtype=np.float32)

def test_cli_drain_processes_only_its_own_id_and_prints(tmp_data, tmp_path, capsys):
    sp = FakeSpotify()
    for i in range(30):
        t = Track(f"spotify:track:{i}", f"S{i}", [(f"a{i%6}", f"A{i%6}")], "al", 2020, 1, 1)
        sp.catalog[t.uri] = t; sp.liked.append((t, "2024-01-01T00:00:00Z"))   # liked tracks must be in the fake catalog
    refresh(sp, ig_dir=tmp_path)
    L = Ledger()
    phone = L.enqueue("imessage", "phone first", imessage_rowid=1)
    mine = L.enqueue("cli", "mine")
    replies = [json.dumps({"title": "Mine", "picks": [{"n": i, "why": ""} for i in range(1, 17)]}), json.dumps({"finds": []})]
    svc = Services(sp=sp, llm=FakeLLM(replies), embedder=E(), lib=load_library())
    results = drain(L, [mine], svc, notify="print")
    assert L.get(mine)["status"] == "done" and L.get(phone)["status"] == "queued"
    assert "https://open.spotify.com/playlist/" in capsys.readouterr().out
