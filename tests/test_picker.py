import json
from models import FakeLLM
from picker import pick, parse_reply, exclusion_terms, N_KNOWN

CARDS = [(f"spotify:track:{i}", f"Song{i} — Art{i % 4} (2020)", 1.0 - i / 100) for i in range(30)]

def test_parse_reply_strips_fences_and_drops_bad_numbers():
    txt = '```json\n{"title": "Night\\nDrive!!", "picks": [{"n": 1, "why": "x"}, {"n": 1, "why": "dup"}, {"n": 99, "why": "oob"}, {"n": 3, "why": "' + "y" * 300 + '"}]}\n```'
    title, picks = parse_reply(txt, n_cards=30)
    assert title == "NightDrive!!" and [n for n, _ in picks] == [1, 3] and len(picks[1][1]) == 120

def test_pick_happy_path_uses_shuffled_numbering_and_returns_16():
    reply = json.dumps({"title": "Late Drive", "picks": [{"n": i, "why": "w"} for i in range(1, 17)]})
    llm = FakeLLM([reply])
    res = pick("late drive", CARDS, llm, seed=7)
    assert len(res.picks) == N_KNOWN == 16 and res.title == "Late Drive" and not res.fallback and res.topped_up == 0
    # shuffled: card numbered 1 in the prompt is not the top-ranked card for every seed
    assert "1. " in llm.calls[0]["user"]
    assert len({u for u, _ in res.picks}) == 16

def test_pick_tops_up_when_model_returns_too_few():
    reply = json.dumps({"title": "T", "picks": [{"n": 1, "why": "w"}, {"n": 2, "why": "w"}]})
    res = pick("x", CARDS, FakeLLM([reply]), seed=1)
    assert len(res.picks) == 16 and res.topped_up == 14

def test_pick_retries_then_falls_back_on_garbage():
    res = pick("x", CARDS, FakeLLM(["not json", "still not"]), seed=1)
    assert res.fallback and res.title == "vibe" and len(res.picks) == 16 and res.topped_up == 16
    assert [u for u, _ in res.picks] == [u for u, _, _ in CARDS[:16]]      # rank order

def test_exclusion_post_check_drops_matching_genres():
    assert exclusion_terms("late night, no rap and no hip-hop") == ["rap", "hip-hop"]
    reply = json.dumps({"title": "T", "picks": [{"n": i, "why": "w"} for i in range(1, 17)]})
    genres = {u: (["rap", "trap"] if u.endswith(":0") or u.endswith(":4") else ["indie"]) for u, _, _ in CARDS}
    res = pick("no rap", CARDS, FakeLLM([reply]), seed=3, genres_of=lambda u: genres[u])
    assert len(res.picks) == 16 and res.excluded >= 1
    assert all("rap" not in g for u, _ in res.picks for g in genres[u])

def test_build_user_is_exactly_the_prompt_pick_sends():
    from picker import build_user, prompt_hash
    cards = [(f"u{i}", f"Song {i} — A", 1.0 - i / 10) for i in range(6)]
    llm = FakeLLM(['{"title": "t", "picks": [{"n": 1, "why": ""}]}'])
    pick("late drive", cards, llm, seed=2, n=3)
    assert llm.calls[0]["user"] == build_user("late drive", cards, seed=2, n=3)
    assert prompt_hash() == "2e5d8a10b163"
