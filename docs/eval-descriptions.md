# Vibes follow-up: song descriptions

Generated 2026-10-27 03:56. Model `mlx-community/gemma-4-31b-it-4bit` (snapshot `696d436c4047`, mlx-lm 0.32.2); picker prompt `2e5d8a10b163`; describe prompt `10eb9c695fbd`; k = 200; 1903 tracks; 26 playlists; metadata-only hold-out.
Spec commit `dbb7492`; first description written 2026-10-26 17:01; runtime 6.8 h over all segments.

Playlists are anonymised as P01… in the order of `docs/eval-report.md`. No names, card text, titles, captions or descriptions appear here.

## Pre-registered hypotheses (spec §3)

**H1 · gemma+desc − gemma, precision@n: no demonstrated effect.** Mean +0.014, 95% CI [-0.031, +0.059] over 26 playlists. Effects from -0.031 to +0.059 remain consistent with the data; this is not evidence of no effect.

**H2 · shortlist recall@200, with − without descriptions: help.** Mean +0.048, 95% CI [+0.015, +0.083] over 26 playlists.

This design detects an H1 effect of about +0.08 with 80% power; smaller real effects usually read as no demonstrated effect. H1 changes both the shortlist and the cards the picker reads, so it does not say which of the two caused an effect.

## Coverage (self-reported by Gemma)

| basis | songs | share of library |
|---|---|---|
| song | 1071 | 56.3% |
| artist | 345 | 18.1% |
| unknown | 487 | 25.6% |
| failed | 0 | 0.0% |

Mean share of shortlisted cards that carry a description: 55.1%.

## Conditions (exploratory, uncorrected)

Mean precision@n with 95% bootstrap CIs over playlists; differences are paired by playlist. W / T / L counts playlists where adding descriptions won, tied or lost.

| condition | without | with | with − without | W / T / L |
|---|---|---|---|---|
| random-shortlist | 0.086 [0.042, 0.138] | 0.115 [0.063, 0.176] | +0.029 [+0.012, +0.049] | 15 / 7 / 4 |
| embed | 0.188 [0.099, 0.294] | 0.232 [0.128, 0.353] | +0.044 [+0.006, +0.094] | 9 / 13 / 4 |
| rerank | 0.128 [0.060, 0.212] | 0.203 [0.109, 0.311] | +0.075 [+0.025, +0.144] | 12 / 13 / 1 |
| gemma | 0.236 [0.130, 0.358] | 0.250 [0.140, 0.372] | +0.014 [-0.031, +0.059] | 11 / 7 / 8 |
| oracle | 0.524 [0.388, 0.660] | 0.565 [0.417, 0.715] | +0.041 [-0.012, +0.098] | 10 / 10 / 6 |
| gemma − embed, both with descriptions | | | +0.018 [-0.017, +0.051] | 12 / 7 / 7 |

Gemma top-up without descriptions: 0.0% of picked songs came from the rank-order fill-in; no usable answer in 0 of 61 recorded calls.

Gemma top-up with descriptions: 0.0% of picked songs came from the rank-order fill-in; no usable answer in 0 of 78 recorded calls.

## Shortlist recall@k (exploratory)

| k | without | with | with − without |
|---|---|---|---|
| 50 | 0.097 [0.054, 0.149] | 0.112 [0.061, 0.174] | +0.015 [+0.001, +0.032] |
| 100 | 0.131 [0.078, 0.194] | 0.172 [0.100, 0.255] | +0.041 [+0.015, +0.071] |
| 150 | 0.166 [0.103, 0.240] | 0.213 [0.129, 0.310] | +0.048 [+0.016, +0.083] |
| 200 | 0.203 [0.134, 0.286] | 0.251 [0.160, 0.354] | +0.048 [+0.015, +0.083] |
| 300 | 0.252 [0.175, 0.342] | 0.304 [0.203, 0.415] | +0.051 [+0.017, +0.086] |

Mean picker prompt: 4641 tokens without descriptions, 6603 with.

## Conditional arm: description shortlist, plain cards for the picker (exploratory)

gemma-plaincards 0.247 [0.141, 0.370]; minus gemma without descriptions +0.011 [-0.027, +0.051]; minus gemma+desc -0.003 [-0.030, +0.022].

Gemma top-up with plain cards: 0.0% of picked songs came from the rank-order fill-in; no usable answer in 0 of 78 recorded calls.

## Per playlist

| id | size | recall@200 without / with | embed without / with | gemma without / with |
|---|---|---|---|---|
| P01 | 12 | 0.17 / 0.08 | 0.08 / 0.08 | 0.17 / 0.08 |
| P02 | 32 | 0.06 / 0.03 | 0.00 / 0.00 | 0.00 / 0.02 |
| P03 | 66 | 0.38 / 0.47 | 0.85 / 0.85 | 0.65 / 0.80 |
| P04 | 311 | 0.07 / 0.09 | 0.20 / 0.15 | 0.08 / 0.30 |
| P05 | 89 | 0.09 / 0.11 | 0.10 / 0.00 | 0.00 / 0.05 |
| P06 | 72 | 0.15 / 0.40 | 0.20 / 0.20 | 0.28 / 0.13 |
| P07 | 230 | 0.21 / 0.21 | 0.45 / 0.40 | 0.82 / 0.62 |
| P08 | 56 | 0.23 / 0.29 | 0.00 / 0.00 | 0.00 / 0.03 |
| P09 | 672 | 0.10 / 0.12 | 0.15 / 0.35 | 0.23 / 0.42 |
| P10 | 55 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| P11 | 48 | 0.19 / 0.25 | 0.00 / 0.10 | 0.18 / 0.18 |
| P12 | 15 | 0.00 / 0.07 | 0.00 / 0.00 | 0.00 / 0.00 |
| P13 | 100 | 0.84 / 0.87 | 0.95 / 1.00 | 1.00 / 1.00 |
| P14 | 72 | 0.06 / 0.06 | 0.00 / 0.00 | 0.00 / 0.00 |
| P15 | 35 | 0.03 / 0.06 | 0.05 / 0.05 | 0.00 / 0.00 |
| P16 | 140 | 0.21 / 0.28 | 0.25 / 0.35 | 0.10 / 0.08 |
| P17 | 33 | 0.18 / 0.15 | 0.05 / 0.00 | 0.03 / 0.02 |
| P18 | 125 | 0.09 / 0.12 | 0.05 / 0.05 | 0.02 / 0.08 |
| P19 | 99 | 0.09 / 0.04 | 0.05 / 0.05 | 0.37 / 0.08 |
| P20 | 38 | 0.63 / 0.84 | 0.45 / 0.55 | 0.72 / 0.70 |
| P21 | 32 | 0.28 / 0.50 | 0.10 / 0.30 | 0.13 / 0.42 |
| P22 | 130 | 0.55 / 0.76 | 0.40 / 0.90 | 0.78 / 0.88 |
| P23 | 35 | 0.17 / 0.20 | 0.05 / 0.15 | 0.10 / 0.12 |
| P24 | 31 | 0.32 / 0.45 | 0.45 / 0.50 | 0.45 / 0.48 |
| P25 | 87 | 0.10 / 0.06 | 0.00 / 0.00 | 0.02 / 0.00 |
| P26 | 15 | 0.07 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

![precision@n with and without descriptions](eval-descriptions.png)
