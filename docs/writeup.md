# Can a local LLM re-rank an embedding shortlist to rebuild my playlists from their names?

> **Written 2026-10-24; follow-up added 2026-10-27.** All results are final, from
> `docs/eval-report.md` and `docs/eval-descriptions.md`. I wrote the method text after seeing
> Gemma's scores on 7 playlists, and the results sections after seeing all of them. The primary
> comparison and the rule for calling it a gain were fixed earlier, in the design doc at 01:19 on
> Oct 22 (commit `e684191`), before the eval code existed. The follow-up's two hypotheses were
> fixed in its own design doc (first committed 12:33 on Oct 26, `4d6fb46`) before any description
> was written. Commit hashes refer to the private development repository.

## Summary

I built Vibes. I text myself a mood ("late drive home, kind of sad, no rap"), and a few minutes
later a Spotify playlist arrives, built from my own library by Gemma 4 31B running on my laptop.
The question behind it: **does the 31B model actually add anything over plain embedding search?**

To test that, I hid each of my 26 real playlists, gave the system only the playlist's name, and
scored how many of the songs it chose were really in the playlist. Embedding search gets 0.19
precision@n (n = the playlist's size, capped at 20). A standard cross-encoder re-ranker does worse
(0.13). The best possible re-ranker of the 200-song shortlist would get 0.52. Gemma gets 0.24.

Gemma is ahead of embedding search by +0.05 on average, but the 95% interval for that difference
(−0.006 to +0.105) includes zero. So by the rule I fixed before the run, this eval does **not**
show that Gemma adds something. Most of its lead comes from 4 of the 26 playlists. It does clearly
beat the cross-encoder (+0.11, interval +0.03 to +0.19). In a separate check, none of the new
songs Gemma proposed were among the liked songs I had hidden from it.

In a follow-up, Gemma wrote a one-line description of how each song sounds, and the descriptions
went into the song cards. More of each playlist then reached the 200-song shortlist (recall 0.20 →
0.25, interval for the change +0.015 to +0.083). Gemma's own score barely moved (+0.014, interval
−0.031 to +0.059), so the follow-up does not show that the descriptions improve the system.

## The system

```
"late drive home, kind of sad, no rap"
   → embed the text (bge-small, 384-d) and take the 200 closest songs from my library
   → Gemma 4 31B (4-bit, MLX, ~18 GB of weights) picks 16 of them, in a closed JSON schema
   → it proposes 10 new songs; Spotify search verifies them; the first 4 that match are kept
   → a Spotify playlist (16 known + 4 new, interleaved) and a push notification
```

Each song is described by a one-line "card": title, artists, year, the playlists it is in, the
year I liked it and, if I posted it, my Instagram caption. Everything runs on one MacBook Pro
(M4 Pro, 48 GB). The only data that leaves the Mac goes to the Spotify API and to a push service,
which receives fixed text only. The mood text never reaches a shell, a URL, a log line or a push,
and a playlist title that repeats a capitalised word or a number from it is replaced with "vibe".

## The eval

### Task

For each eligible playlist (one I own, at least 10 tracks, not a default name like "My playlist
#3", not a utility list, not one Vibes made), the playlist's name (plus its description, if any)
becomes the mood text. The system picks n = min(size, 20) songs from my whole library (1,903
tracks, the hidden playlist's songs included). Score: **precision@n**, the share of picks that are
really in the playlist.

26 playlists qualify. They range from 12 to 672 tracks (median 61); 23 of them use n = 20.

### Conditions

| condition | how songs are chosen | role |
|---|---|---|
| random | n random songs from the 200-song shortlist | floor |
| embed | the n songs closest to the name | the baseline to beat |
| rerank | the shortlist re-scored by a cross-encoder (`BAAI/bge-reranker-base`) | a re-ranker without an LLM |
| gemma | the production prompt over the shuffled shortlist, asked for n songs (at most 3 per artist) | the system |
| oracle | as many true playlist songs as the shortlist contains | ceiling for any re-ranker |

Gemma only re-ranks the shortlist, so the oracle bounds what it can reach. If a playlist's songs
never make the top 200, no model can recover them. If Gemma's reply holds fewer than n usable
picks, the rest are filled in embedding order. This never happened in the 61 of 78 calls that
record it.

Model settings: `mlx-community/gemma-4-31b-it-4bit`, thinking off, temperature 0.7, top-p 0.95,
up to 1,200 output tokens. Seeds 0–2 set both the order the cards are shuffled into and the
sampling.

### Leakage control

The cards normally list the playlists a song is in, which would give the answer away. There are two
hold-out modes:

- **metadata-only (primary):** cards carry no playlist names at all. The only indirect cue left is
  the "liked" date: a song I never liked is in the library only because some playlist contains it.
  That cue carries no signal here. Among shortlisted songs, the ones I never liked belong to the
  hidden playlist 8% of the time, and the ones I liked 11% of the time.
- **as-deployed (secondary):** only the hidden playlist's name is removed. This is closer to real
  use, but it leaks. A card that lists no playlists and has no "liked" date must belong to the
  hidden playlist, and that is true of 38% of a playlist's songs on average. A no-model picker
  that takes those cards first, then fills in embedding order, scores 0.34, nearly double
  embedding search (0.18). So I run Gemma only in the primary mode and report this one for the
  no-model conditions, with that cue as its own row.

### Statistics

The unit of analysis is the playlist. Gemma's 3 seeds (and random's 3 draws) are averaged within
each playlist. Then a 95% bootstrap CI is taken over playlists (10,000 resamples, fixed seed). The
headline comparison is the **paired per-playlist difference gemma − embed on the metadata-only
hold-out**. Gemma counts as adding something if that difference's CI excludes zero; I also give
the win/tie/loss count across playlists, and gemma − rerank to separate the LLM from re-ranking
in general. With 26 playlists the intervals are wide. Some playlists
share songs, so the playlists aren't fully independent, and the true intervals are, if anything,
wider.

### Choosing the shortlist size

A model-free pilot on the same 26 playlists measured how many of a playlist's songs land in the
top k (metadata-only):

| k | 50 | 100 | 150 | 200 | 300 |
|---|---|---|---|---|---|
| mean recall@k | 0.097 | 0.131 | 0.166 | 0.203 | 0.252 |

The rule fixed in advance was to take the smallest k within 5 percentage points of k = 300. That
gives k = 200 by a margin of 0.001, with a prompt of about 5,400 tokens.

## Results

### Reconstruction (26 playlists)

| condition | metadata-only (primary) | as-deployed (leaky) |
|---|---|---|
| random | 0.086 [0.042, 0.138] | 0.087 [0.048, 0.133] |
| embed | 0.188 [0.099, 0.294] | 0.184 [0.096, 0.290] |
| rerank | 0.128 [0.060, 0.212] | 0.196 [0.104, 0.307] |
| missing-field cue | — | 0.344 [0.224, 0.477] |
| gemma | 0.236 [0.130, 0.358] | not run |
| oracle | 0.524 [0.388, 0.660] | 0.536 [0.401, 0.673] |
| **gemma − embed (paired)** | **+0.048 [−0.006, +0.105]** | |
| gemma − rerank (paired) | +0.108 [+0.034, +0.192] | |

Mean precision@n with 95% bootstrap CIs over playlists. Shortlist recall@200 is 0.203
(metadata-only) and 0.212 (as-deployed).

What the baselines already show:

- **There is room above embeddings.** Embedding search reaches about a third of the ceiling.
  The gap between them is 0.34 [0.24, 0.44] (paired bootstrap over playlists), which is the most
  a re-ranker could add.
- **The shortlist is a hard limit.** For 6 of the 26 playlists the ceiling is below 0.2: the top
  200 holds too few of their songs for any re-ranker to do well. For 3 playlists, embedding search
  already matches the ceiling.
- **A standard re-ranker makes things worse.** The cross-encoder loses to embedding search by
  −0.060 [−0.098, −0.025] (paired; 3 wins, 10 ties, 13 losses). It rates almost every song card
  as irrelevant: in six shortlists I sampled, 97–100% of cards score below 0.01, where a matching
  text passage scores about 0.7. It scores "Someone Like You — Adele" no higher for "sad rainy
  night" than "Happy — Pharrell Williams". Nothing in a song card says how the song sounds. So if Gemma beats embedding search, the gain has to come from what the LLM knows about
  the songs, not from re-ranking as such.
- **Embedding precision is about the same in both modes** (0.188 vs 0.184).

What Gemma adds:

- **A lead over embedding search that this eval cannot confirm.** Gemma averages 0.236 against
  embedding search's 0.188. Paired by playlist, the difference is +0.048 [−0.006, +0.105]. Gemma
  wins on 12 playlists, ties on 7 and loses on 7. The interval includes zero, so by the rule I set
  in advance this is not a demonstrated gain.
- **The lead is concentrated.** Four playlists improve by 0.27 to 0.38. Without them, the mean
  difference is −0.004. Six of the seven ties are playlists where both score zero, mostly ones
  whose songs barely reach the shortlist. The largest loss is −0.20.
- **It clearly beats the cross-encoder**, by +0.108 [+0.034, +0.192]. So whatever Gemma does add
  comes from knowing the songs, not from re-ranking as such.
- **Its answers are stable and complete.** The mean spread across the 3 seeds within a playlist
  is 0.032 (standard deviation). The embedding fill-in never fired in the 61 calls that record it,
  so none of Gemma's score there is borrowed from embedding search.

![precision@n by condition, with 95% CIs](eval-reconstruction.png)

### Discovery

A separate check covers the "new songs" step. It hides a random 20% of my liked songs, runs the
picker and the song proposer for 10 playlists (3 hiding seeds), and counts how many of up to 10
verified proposals are hidden liked songs (hits@10). The baseline takes the artists Gemma picked
and uses Spotify's first search result for each one that is not in my visible library. It skips
the artists the proposer is told to avoid (any artist on more than one pick), so both sides draw
on the same artists. Runs are averaged within playlist and compared as a paired difference over
playlists. Both match exact Spotify track IDs, so another release of the same song counts as a
miss.

30 runs covered 20 playlists. About 7% of the library was hidden in each run.

| condition | mean hits@10 | 95% CI | mean verified candidates |
|---|---|---|---|
| gemma new finds | 0.00 | [0.00, 0.00] | 6.4 |
| same-artist search | 0.53 | [0.23, 0.90] | 8.9 |
| gemma − same-artist search (paired) | −0.53 | [−0.90, −0.23] | |

**Gemma never proposed one of my hidden liked songs,** in any of the 30 runs. The baseline found
about one every two runs. That result is narrower than it looks:

- **The metric only credits songs I already liked.** Gemma is asked for songs that fit the mood and
  are new to me, so a good proposal I've never heard scores zero. The baseline takes the top search
  result for artists I already listen to, and those are the songs I'm most likely to have liked.
- **A hit needs the exact track ID, but that doesn't explain the zero.** If Gemma names the right
  song and Spotify search returns another release of it first, that counts as a miss. To measure
  how often this happens, I took 60 hidden liked songs and ran their exact titles and artists
  through the same search and match step. 51 came back as the very track in my library, and 9 as
  another release. So about 85% of correct proposals would count. That costs some hits, but it
  can't turn real successes into a flat zero over 30 runs.

So this shows that Gemma's proposals don't recover my hidden likes. It says little about whether
they're good songs to add.

## Follow-up: song descriptions

The shortlist is the hard limit above: only a fifth of a playlist's songs reach the top 200, and
nothing in a card says how a song sounds. So I had Gemma describe every song in the library once.
It sees only each song's title, artists, album and year (no playlists, liked dates or captions), 20
songs per call in a fixed shuffled order, at temperature 0. It writes up to 12 words on tempo,
energy, mood and style, and says whether it knows the song itself, only the artist, or neither.
A known song's card gets `sound: …` right after its title line; a song known only by its artist
gets `artist sound: …`; an unknown song's card is unchanged. The new cards feed both the embedding
search that builds the shortlist and the cards Gemma reads when it picks. Everything else (26
playlists, metadata-only hold-out, k = 200, seeds 0–2, the picker prompt) is the same as above, and
Gemma's runs without descriptions are the cached ones from the main eval.

The design doc fixed two hypotheses and a rule before the run (spec commit `dbb7492`; the first
description was written at 17:01 on Oct 26). Each paired difference gets "help" if its 95% interval
lies above zero, "hurt" if below, and "no demonstrated effect" otherwise.

| hypothesis | mean | 95% CI | verdict |
|---|---|---|---|
| **H1** · Gemma's precision@n, with − without descriptions | +0.014 | [−0.031, +0.059] | no demonstrated effect |
| **H2** · shortlist recall@200, with − without descriptions | +0.048 | [+0.015, +0.083] | help |

H2 says the descriptions get more of each playlist into the shortlist: recall@200 rises from 0.203
to 0.251. H1 says this eval can't tell whether they change what Gemma picks. Effects from −0.031 to
+0.059 remain consistent with the data, so this is not evidence of no effect either. The design
could detect an effect of about +0.08 with 80% power. Gemma wins on 11 playlists, ties on 7 and
loses on 8. H1 changes both the shortlist and the cards Gemma reads, so it can't say which of the
two any effect came from.

**Exploratory results** (not pre-registered as tests, no correction for multiple comparisons):

| condition | without | with | with − without |
|---|---|---|---|
| random from shortlist | 0.086 [0.042, 0.138] | 0.115 [0.063, 0.176] | +0.029 [+0.012, +0.049] |
| embed | 0.188 [0.099, 0.294] | 0.232 [0.128, 0.353] | +0.044 [+0.006, +0.094] |
| rerank | 0.128 [0.060, 0.212] | 0.203 [0.109, 0.311] | +0.075 [+0.025, +0.144] |
| gemma | 0.236 [0.130, 0.358] | 0.250 [0.140, 0.372] | +0.014 [−0.031, +0.059] |
| oracle | 0.524 [0.388, 0.660] | 0.565 [0.417, 0.715] | +0.041 [−0.012, +0.098] |
| gemma − embed (paired) | +0.048 [−0.006, +0.105] | +0.018 [−0.017, +0.051] | |

- **The methods that don't use the LLM changed more than Gemma did.** The cross-encoder changed by
  +0.075 and embedding search by +0.044, while Gemma changed by +0.014. With descriptions, Gemma's
  lead over embedding search is +0.018 [−0.017, +0.051], down from +0.048. One reading is that the
  descriptions hand the simpler methods some of what Gemma already knew about the songs, but this
  eval doesn't test that.
- **Shortlist recall changes at every size:** +0.015 at k = 50, +0.041 at 100, +0.048 at 150 and
  200, +0.051 at 300.
- **The cheaper variant scores about the same.** In it, the description shortlist is kept but
  Gemma reads today's plain cards, so the prompt doesn't grow. It ran because H1 was not "help" and
  H2 was. It scores 0.247 [0.141, 0.370]: +0.011 [−0.027, +0.051] over Gemma without descriptions
  and −0.003 [−0.030, +0.022] against Gemma with them. With descriptions in the cards, the picker
  prompt is about 40% longer (6,603 against 4,641 tokens of prompt text on average).
- **Coverage, as Gemma reports it.** Gemma says it knows 56% of the library's songs (1,071), knows
  only the artist for 18% (345), and doesn't know 26% (487). No reply failed to parse. These
  labels are Gemma's own claim and I haven't checked them, so a "known" song's description may
  still be wrong. On average, 55% of the cards in a shortlist carry a description.
- **Answers stayed complete.** The embedding fill-in never fired in any of the 78 calls with
  descriptions or the 78 with plain cards.

The whole follow-up, describing the library included, took 6.8 hours on a 45 W charger.

Since Nov 2 the live app uses the descriptions for the shortlist only, as in the cheaper variant, so
picks take as long as before. Its effect there is unmeasured and could be smaller than in the eval,
or negative: live cards carry playlist names, and texted moods are not playlist names.

![precision@n with and without descriptions](eval-descriptions.png)

## Engineering notes

- **Two models at once crashed the Mac.** The phone poller (19 GB in memory) and an unrelated
  37 GB MLX benchmark were loaded at the same time, and the GPU driver kernel-panicked. My guard
  checked process names and wired memory, and both missed the benchmark. It turned out `ps` cannot
  see MLX's Metal buffers: a process holding a 2 GB array showed 0.03 GB of resident memory, while
  `top`'s memory footprint showed 2.1 GB. The guard now refuses to load if any other process has a
  footprint of 6 GB or more, and it re-checks before every model call. A long eval that hits this
  exits cleanly and resumes from its cache.
- **Speed depends on the charger.** On a 45 W charger the M4 Pro is power-limited. One pick took
  264 s from a terminal and 328 s under launchd's default scheduling. My 180 s timeout failed
  every request. I raised the timeout to 600 s and ran the poller as an interactive process. I
  also wrote a runner that only runs the eval on a charger of 40 W or more. A 20 W phone charger
  reports mains power, but the battery still drains under the model, and a 45 W charger only
  holds it level. The runner stops the eval after 2 minutes without such a charger and resumes it
  from the cache later.
- **The Spotify API for new developer apps exposes far less than its documentation.** Artist
  genres, top tracks and track popularity are all gone or return 403, and `public: false` is
  accepted but ignored. As a result, the "no rap" genre filter does nothing (the model alone
  honours exclusions), and the discovery baseline uses search order in place of popularity. I
  found each restriction live, then handled and tested it.
- **Spotify rate limits can mean "come back in 11 hours".** Soon after the eval's discovery step
  (several hundred searches in about an hour), Spotify answered every request with 429 and a
  Retry-After of 38,858 s. The Spotify client's retry policy obeys that header (urllib3 clips it to
  6 hours and retries up to 3 times). A request I texted at 6 am therefore slept all day, with the
  model loaded and the lock held, and no notification came. Now a Retry-After of up to 60 s is
  waited out, and anything longer fails the request at once and sends a "spotify_limited" push.
  A Spotify timeout earlier the same night had stopped the eval for good. It now exits as
  resumable, and the runner retries.

## Limitations

- **26 playlists from one person.** The confidence intervals are wide, and none of this shows how
  the system does on anyone else's taste.
- **A playlist's name is a rough stand-in for a mood.** Some names are inside jokes or people's
  names. The eval keeps them rather than tuning the set toward names that describe a mood.
- **Each name has one right answer.** All conditions share one answer key, but a method that
  picks good songs I never filed under that name is penalised more. So this measures
  reconstruction, not playlist quality.
- **One non-LLM re-ranker.** The cross-encoder is a general-purpose passage re-ranker. One trained
  on music metadata, or given lyrics or audio, might do better.
- **One small embedding model, one LLM, one prompt.** I didn't search over prompts, and I didn't
  compare against hosted models.
- **The descriptions are unchecked.** The same model writes them and then picks from them, and how
  well it knows each song is its own claim. A quarter of the library gets no description at all.

## Reproducing

`vibes eval --pilot` picks k, and `vibes eval` runs everything (resumable; several hours on a
140 W charger, much longer on a smaller one). `vibes eval --descriptions` runs the follow-up from
the main eval's cache (also resumable). The test suite (`pytest`) uses fake Spotify and
model clients, so it needs neither. See `README.md`.
