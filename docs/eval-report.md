# Vibes eval report

Generated 2026-10-24 05:08. Model `mlx-community/gemma-4-31b-it-4bit`, prompt hash `2e5d8a10b163`, k = 200 (pilot), card schema v1. Re-ranker `BAAI/bge-reranker-base` (cross-encoder over the same shortlist, no LLM).
Library: 1903 tracks, 38 user playlists, 26 eligible for reconstruction. Runtime 56 min.
Artists with genres: 0 of 1177 (Spotify returns none to this app, so the genre exclusion pre-filter is inactive and cards carry no genres).

Playlists are anonymised as P01…; no names, descriptions, track titles or captions appear here.

## Pilot: shortlist recall@k (metadata-only)

| k | mean recall |
|---|---|
| 50 | 0.097 |
| 100 | 0.131 |
| 150 | 0.166 |
| 200 | 0.203 |
| 300 | 0.252 |

Chosen k = 200; prompt ≈ 5422 tokens; timed model call: 62.4 s.

## 5.1 Playlist reconstruction — precision@n (n = min(size, 20))

Unit of analysis is the playlist; seeds averaged within playlist; 95% bootstrap CI over playlists (10k resamples). With ~25 playlists the CIs are wide.

### Hold-out: metadata-only

| condition | mean | 95% CI |
|---|---|---|
| random-shortlist | 0.086 | [0.042, 0.138] |
| embed | 0.188 | [0.099, 0.294] |
| rerank | 0.128 | [0.060, 0.212] |
| gemma | 0.236 | [0.130, 0.358] |
| oracle | 0.524 | [0.388, 0.660] |
| gemma − embed (paired) | +0.048 | [-0.006, +0.105] |
| gemma − rerank (paired) | +0.108 | [+0.034, +0.192] |
| rerank − embed (paired) | -0.060 | [-0.098, -0.025] |
| oracle − embed (paired) | +0.337 | [+0.238, +0.438] |

Shortlist recall@k (ceiling context): 0.203. Playlists with oracle < 0.2: 6; where embed already equals oracle: 3.

Gemma vs embed, per playlist: 12 wins, 7 ties, 7 losses. Mean within-playlist seed SD for gemma: 0.032.

Gemma top-up: 0.0% of picked songs came from the rank-order fill-in (an embed-like share of the gemma score); no usable answer in 0 of 61 calls. Counted over calls recorded after 2026-10-22; earlier cached results lack the field.

### Hold-out: as-deployed

Gemma is not run in this mode. A song I never liked is in the library only because some playlist holds it, so a card with no playlists and no liked date belongs to the hidden playlist: the mode leaks. The missing-field cue row is a no-model picker that takes those cards first, then fills in shortlist order.

| condition | mean | 95% CI |
|---|---|---|
| random-shortlist | 0.087 | [0.048, 0.133] |
| embed | 0.184 | [0.096, 0.290] |
| rerank | 0.196 | [0.104, 0.307] |
| missing-field cue | 0.344 | [0.224, 0.477] |
| oracle | 0.536 | [0.401, 0.673] |
| rerank − embed (paired) | +0.012 | [-0.025, +0.050] |
| oracle − embed (paired) | +0.352 | [+0.242, +0.463] |

Shortlist recall@k (ceiling context): 0.212. Playlists with oracle < 0.2: 6; where embed already equals oracle: 3.

### Per playlist

| id | size | artists | max Jaccard | meta gemma / rerank / embed / oracle | as-d rerank / embed / cue / oracle |
|---|---|---|---|---|---|
| P01 | 12 | 1 | 0.02 | 0.17 / 0.08 / 0.08 / 0.17 | 0.08 / 0.08 / 0.17 / 0.17 |
| P02 | 32 | 25 | 0.02 | 0.00 / 0.00 / 0.00 / 0.10 | 0.00 / 0.05 / 0.40 / 0.45 |
| P03 | 66 | 40 | 0.28 | 0.65 / 0.75 / 0.85 / 1.00 | 0.90 / 0.85 / 0.85 / 1.00 |
| P04 | 311 | 302 | 0.32 | 0.08 / 0.05 / 0.20 / 1.00 | 0.25 / 0.05 / 0.05 / 1.00 |
| P05 | 89 | 82 | 0.22 | 0.00 / 0.00 / 0.10 / 0.40 | 0.00 / 0.05 / 0.05 / 0.40 |
| P06 | 72 | 53 | 0.04 | 0.28 / 0.10 / 0.20 / 0.55 | 0.15 / 0.05 / 0.45 / 0.80 |
| P07 | 230 | 201 | 0.21 | 0.82 / 0.20 / 0.45 / 1.00 | 0.15 / 0.30 / 0.35 / 1.00 |
| P08 | 56 | 36 | 0.06 | 0.00 / 0.10 / 0.00 / 0.65 | 0.15 / 0.00 / 0.65 / 0.70 |
| P09 | 672 | 544 | 0.62 | 0.23 / 0.15 / 0.15 / 1.00 | 0.25 / 0.25 / 0.25 / 1.00 |
| P10 | 55 | 52 | 0.13 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| P11 | 48 | 44 | 0.15 | 0.18 / 0.05 / 0.00 / 0.45 | 0.20 / 0.10 / 0.30 / 0.40 |
| P12 | 15 | 17 | 0.13 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| P13 | 100 | 60 | 0.00 | 1.00 / 0.70 / 0.95 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| P14 | 72 | 57 | 0.13 | 0.00 / 0.00 / 0.00 / 0.20 | 0.00 / 0.00 / 0.00 / 0.10 |
| P15 | 35 | 39 | 0.08 | 0.00 / 0.00 / 0.05 / 0.05 | 0.10 / 0.00 / 0.00 / 0.15 |
| P16 | 140 | 116 | 0.07 | 0.10 / 0.25 / 0.25 / 1.00 | 0.65 / 0.40 / 1.00 / 1.00 |
| P17 | 33 | 20 | 0.10 | 0.03 / 0.00 / 0.05 / 0.30 | 0.05 / 0.25 / 0.25 / 0.30 |
| P18 | 125 | 122 | 0.15 | 0.02 / 0.05 / 0.05 / 0.55 | 0.10 / 0.05 / 0.05 / 0.45 |
| P19 | 99 | 44 | 0.09 | 0.37 / 0.00 / 0.05 / 0.45 | 0.00 / 0.05 / 0.40 / 0.50 |
| P20 | 38 | 33 | 0.13 | 0.72 / 0.25 / 0.45 / 1.00 | 0.25 / 0.35 / 0.75 / 0.95 |
| P21 | 32 | 31 | 0.04 | 0.13 / 0.00 / 0.10 / 0.45 | 0.10 / 0.10 / 0.25 / 0.35 |
| P22 | 130 | 50 | 0.04 | 0.78 / 0.10 / 0.40 / 1.00 | 0.20 / 0.20 / 1.00 / 1.00 |
| P23 | 35 | 27 | 0.12 | 0.10 / 0.00 / 0.05 / 0.30 | 0.00 / 0.10 / 0.15 / 0.20 |
| P24 | 31 | 21 | 0.18 | 0.45 / 0.45 / 0.45 / 0.50 | 0.50 / 0.50 / 0.50 / 0.60 |
| P25 | 87 | 63 | 0.22 | 0.02 / 0.05 / 0.00 / 0.45 | 0.00 / 0.00 / 0.00 / 0.35 |
| P26 | 15 | 19 | 0.03 | 0.00 / 0.00 / 0.00 / 0.07 | 0.00 / 0.00 / 0.07 / 0.07 |

![reconstruction](eval-reconstruction.png)

## 5.2 Discovery — hits@10 among hidden liked songs

30 (playlist, hiding-seed) runs over 20 playlists; runs are averaged within playlist and the 95% bootstrap CI is over playlists. A run with no candidates counts as 0 hits (0 for gemma, 0 for the baseline). Fraction of tracks hidden ≈ 0.07.

| condition | mean hits@10 | 95% CI | mean candidates |
|---|---|---|---|
| gemma new finds | 0.00 | [0.00, 0.00] | 6.4 |
| same-artist-search | 0.53 | [0.23, 0.90] | 8.9 |
| gemma − same-artist-search (paired by playlist) | -0.53 | [-0.90, -0.23] | |

Baseline: for each artist of the gemma picks that gemma's proposer may use (artists on more than one pick are off limits to both), the first track Spotify search returns for that artist that is not in the visible library. The spec's top-tracks endpoint is 403 for this app and tracks carry no popularity, so search order stands in for popularity. Both sides match exact track ids, so another release of a hidden song counts as a miss.
