# vibes

Text yourself a mood, get a Spotify playlist built from your own library by a model
running on your Mac. Nothing leaves the machine except Spotify API calls and a
fixed-vocabulary push notification.

**The result, in one picture.** I hid each of my 26 playlists and asked the system to rebuild
it from the playlist's name alone. Left panel (the pre-registered comparison): Gemma 0.24
precision@n vs plain embedding search 0.19. The 95% interval for that difference includes zero,
so the eval does not show that the 31B model adds anything. It does beat a cross-encoder
re-ranker. Full write-up, including the right panel: [`docs/writeup.md`](docs/writeup.md).

![precision@n by condition, with 95% CIs](docs/eval-reconstruction.png)

```
iMessage to self:  vibe: late drive home, kind of sad, no rap
         ↓ (launchd poller, every 2 min, reads Messages' chat.db read-only)
   library.sqlite ──► bge-small shortlist (k=200) ──► Gemma 4 31B picks 16 ──► 4 verified new finds
         ↓
   Spotify playlist "vibe: Midnight Melancholy Drive"  +  ntfy push "vibe ready · 20 songs"
```

The same pipeline runs from the terminal: `vibes "rainy sunday, slow coffee songs"`.

## Why it exists

Two reasons, and the second is the interesting one.

1. A playlist generator that knows my taste because it only picks from songs I already
   saved, with a small controlled dose of new music (4 known : 1 new).
2. An honest evaluation of whether a local LLM adds anything over embeddings. `vibes eval`
   hides each of my real playlists, hands the system only the playlist's name, and asks it
   to rebuild the playlist from my library. Five conditions are scored the same way:

   | condition | what picks the songs |
   |---|---|
   | random-shortlist | random draw from the embedding shortlist |
   | embed | top-n by embedding similarity to the name |
   | rerank | top-n of the shortlist by a cross-encoder (`bge-reranker-base`, no LLM) |
   | gemma | the deployed pipeline (shortlist → model picks) |
   | oracle | the hidden playlist itself (upper bound) |

   Metric is precision@n with n = min(playlist size, 20), bootstrap CI over playlists.
   Gemma runs only with playlist names stripped from every card: when only the hidden
   playlist's name is removed, a card with no playlists and no liked date gives the answer
   away (the report's `missing-field cue` row shows how much).
   A separate discovery check hides 20 % of liked songs and asks whether the "new finds"
   step rediscovers them versus a same-artist-search baseline. Results, anonymised,
   land in `docs/eval-report.md` and `docs/eval-reconstruction.png`.

## Design choices worth knowing

- **Exactly 16 known songs** from the library per playlist, plus 0–4 new finds in slots
  5/10/15/20. Shortlist cards are shuffled per request so the model cannot learn a rank bias.
- **The vibe text is data, never code.** It is passed to the model and stored in the ledger.
  It never reaches a shell, a filename, a URL, a header, a push, or a log line.
- **Pushes are fixed-form.** `vibe ready` / `{n} songs` / a click link, or an error kind from a
  closed enum (`spotify_auth`, `model_missing`, `model_busy`, `no_library`, `rate_limited`,
  `timeout`, `error`). No model text, no user text, ever.
- **Playlist titles are sanitised.** If the model's title echoes a capitalised word or digit
  run from the vibe text, it is dropped to plain "vibe" so private phrasing does not leak into
  Spotify.
- **Memory guard.** The 31B model needs ~18 GB. Before loading, the process checks
  `hw.memsize − (wired + compressor)` ≥ 24 GB and that no other process holds a model
  (any footprint ≥ 6 GB in `top`, or a civ-sim / mlx-lm / `vibes eval` argv). Refusals leave the
  request queued and retry; the third refusal fails it. The footprint check repeats before every
  model call, so a job that starts mid-run stops the eval (exit 3, resumable) instead of
  sharing the GPU — two models at once kernel-panicked the Mac on 2026-10-22.
- **One model at a time.** A pid lock (`data/vibes.lock`, stale after 2 h or a dead pid)
  serialises the poller, the CLI and the eval.
- **Rate limits** on texted requests: 3 per pass, 10 per rolling hour.
- **Song descriptions steer the shortlist, not the prompt.** Each song's one-line, Gemma-written
  description of how it sounds (`sound: …`) is added only to the text that embedding search uses to
  build the 200-song shortlist; Gemma still reads the plain cards, so picks take as long as before.
  In the eval this put more of each playlist into the shortlist (recall@200 0.20 → 0.25) but showed
  no demonstrated gain in the final picks. The live effect is unmeasured and could be smaller, or
  negative: live cards carry playlist names (the eval hid them), the eval's moods were playlist
  names rather than texted moods, and the descriptions are Gemma's own unchecked claims.
  `vibes descriptions off` turns it off (`on`, `status`); switching re-embeds about 1,400 cards once.
- **Refresh describes new songs.** `vibes library refresh` asks Gemma to describe up to 200 songs
  added since the last refresh (about a minute per 20), only on a charger of 40 W or more, with no
  other big model running and nothing else holding the lock. A texted vibe waits while it runs and
  stops it early between batches. Songs it skips keep plain cards until the next refresh.

## Spotify API facts (dev-mode app, Oct 2026)

Found live; each one is handled in `spotify_client.py` and tested.

- Playlist entries arrive under `item`, not `track`.
- Batch `GET /artists` returns 403, and single artists carry no `genres` key at all, so the
  genre exclusion pre-filter is inert and the model alone honours "no rap".
- `GET /users/{id}/playlists` returns 403; create via `POST /me/playlists`.
- `public: false` on create and on `PUT /playlists/{id}` is accepted and ignored; readback
  stays `public: true`. The ledger records this as `public_mismatch`.
- `GET /artists/{id}/top-tracks` returns 403, search rejects `limit` > 10, and tracks carry no
  `popularity`. The discovery baseline therefore uses artist-filtered search order
  (`same-artist-search`) in place of top tracks.
- A playlist object's track list is now `items` (search results still use `tracks`).

## Layout

| file | responsibility |
|---|---|
| `vibes.py` | CLI: `vibe`, `library refresh`, `inbox`, `install`, `eval` |
| `library.py` | `data/library.sqlite`: liked songs, owned playlists, memberships, Instagram captions |
| `shortlist.py` | card text, bge-small embeddings, top-k shortlist |
| `picker.py` | prompt, closed JSON schema, parse, exclusion terms, title sanitiser |
| `discover.py` | new-find candidates: the model proposes songs, Spotify search verifies them by fuzzy match |
| `builder.py` | interleave known/new, create playlist, set private, read back |
| `pipeline.py` | one request end to end with a 600 s model timeout |
| `ledger.py` | `data/requests.sqlite`: queue, claim, finish, fail, stale recovery |
| `inbox.py` | chat.db scan, watermark, lock, rate limits, launchd plist |
| `push.py` | ntfy, fixed vocabulary, topic from the macOS Keychain |
| `llm.py` | `MlxLLM` (mlx-lm, Gemma 4 31B 4-bit), memory and process guards |
| `evaluate.py` | the eval, result cache, report and chart |
| `models.py` | `Track`, `Playlist`, `Artist`, `LLM`/`Spotify` protocols, fakes for tests |

Design docs and implementation plans (`docs/superpowers/`) are kept in the private development
repository; `docs/writeup.md` and the two eval reports summarise what they fixed in advance.

## Running it

```sh
python3.13 -m venv .venv && .venv/bin/pip install spotipy python-dotenv numpy matplotlib mlx-lm sentence-transformers pytest
cp .env.example .env          # SPOTIPY_CLIENT_ID / SECRET / REDIRECT_URI from a Spotify dev app
.venv/bin/python vibes.py library refresh   # first run opens the Spotify consent page
.venv/bin/python vibes.py "late drive home, kind of sad, no rap"
.venv/bin/python vibes.py install           # launchd poller + ~/.local/bin/vibes shim
.venv/bin/python vibes.py descriptions status  # on | off: song descriptions in search (re-embeds once, ~1 min)
.venv/bin/python vibes.py eval --pilot      # picks k; then: vibes eval  (several hours)
nohup scripts/eval_on_ac.sh >/dev/null 2>&1 </dev/null & disown   # full eval, only on a charger of 40 W or more; log in ~/Library/Logs/vibes/eval.log
# song-descriptions follow-up: Gemma describes
# every song once, then the metadata-only reconstruction reruns with the descriptions on the cards (~5 h on 140 W);
# report docs/eval-descriptions.md
VIBES_EVAL_CMD=".venv/bin/python vibes.py eval --descriptions" nohup scripts/eval_on_ac.sh >/dev/null 2>&1 </dev/null & disown
.venv/bin/python -m pytest -q
```

The poller needs the interpreter in `.venv/bin/python` to have Full Disk Access so it can
read `~/Library/Messages/chat.db`. The ntfy topic lives in the Keychain as `ntfy-topic`.
`.env`, `.cache` (OAuth token) and `data/` are git-ignored and mode 0600/0700.
