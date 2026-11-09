# tests/test_push.py
from push import payload_ready, payload_failed, ALLOWED_TITLES, ALLOWED_BODIES

def test_payloads_are_fixed_form():
    t, b, h = payload_ready(17, "https://open.spotify.com/playlist/x", push_link=True)
    assert t == "vibe ready" and b == "17 songs" and h == {"Click": "https://open.spotify.com/playlist/x"}
    assert payload_ready(16, "u", push_link=False)[2] == {}
    t, b, h = payload_failed("spotify_auth")
    assert (t, b, h) == ("vibe failed", "spotify_auth", {})
    assert t in ALLOWED_TITLES and b in ALLOWED_BODIES | {f"{n} songs" for n in range(0, 21)}
    try: payload_failed("Traceback: secret"); assert False
    except ValueError: pass
