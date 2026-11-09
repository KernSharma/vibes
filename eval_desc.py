"""`vibes eval --descriptions`: the song-descriptions follow-up (spec 2026-10-26, rev 2)."""
from __future__ import annotations
import os, random, time
import numpy as np
from config import load_config
from describe import DescStore, describe_library, describe_hash, library_fingerprint
from evaluate import (PRIMARY, K_GRID, EvalDB, Embeds, bootstrap_ci, cache_key, eligible_playlists, precision_at_n, recall_grid,
                      run_reconstruction, vibe_of)
from paths import ROOT
from picker import prompt_hash
from shortlist import CARD_SCHEMA_VERSION, shortlist

CONDS = ["random-shortlist", "embed", "rerank", "gemma", "oracle"]
COLOUR = {"without": "#6a8caf", "with": "#c2714f"}

def verdict(xs) -> tuple[str, float, float, float]:
    lo, hi = bootstrap_ci(xs); m = float(np.mean(xs))
    return ("help" if lo > 0 else "hurt" if hi < 0 else "no demonstrated effect"), m, lo, hi

def verdict_line(name: str, xs) -> str:
    word, m, lo, hi = verdict(xs)
    line = f"**{name}: {word}.** Mean {m:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}] over {len(xs)} playlists."
    if word == "no demonstrated effect":
        line += f" Effects from {lo:+.3f} to {hi:+.3f} remain consistent with the data; this is not evidence of no effect."
    return line

def _paired(base, withd, key) -> list[float]:
    assert [b["pid"] for b in base] == [w["pid"] for w in withd]
    return [w[f"{PRIMARY}/{key}"] - b[f"{PRIMARY}/{key}"] for b, w in zip(base, withd)]

def h1(base, withd): return _paired(base, withd, "gemma")
def h2(base, withd): return _paired(base, withd, "shortlist_recall")

def arm_due(base, withd) -> bool:
    """Spec §3: the plain-card arm runs only if H1 is not "help" and H2 is "help"."""
    return verdict(h1(base, withd))[0] != "help" and verdict(h2(base, withd))[0] == "help"

def drift_reason(lib, store, model_id, k, pids, seeds, embedder=None, check_cache=True) -> str | None:
    """Spec §6 step 0: None if the run may go ahead, else why not (counts and ids only). Each cached
    2026-10-24 random-shortlist score is recomputed without a model; if one differs, the library, the
    cards or a vibe changed since then and the pairing with the cached gemma rows is off."""
    fp, old = library_fingerprint(lib), store.get("library_fingerprint")
    if old is None: store.set("library_fingerprint", fp)
    elif old != fp: return f"library changed since this run started (fingerprint {old} → {fp})"
    if not check_cache: return None
    db, ph, E = EvalDB(), prompt_hash(), Embeds(lib, embedder)
    for pid in pids:
        truth = set(lib.members[pid]); n = min(len(truth), 20)
        uris, _texts, emb = E.get(pid, PRIMARY)
        topk = [u for u, _ in shortlist(embedder([vibe_of(lib, pid)])[0], uris, emb, k)]
        for seed in range(seeds):
            gemma, rand = (db.get(cache_key(c, pid, seed, model_id, ph, CARD_SCHEMA_VERSION, PRIMARY, k)) for c in ("gemma", "random-shortlist"))
            if gemma is None or rand is None: return f"no cached 2026-10-24 rows for playlist {pid[:6]} seed {seed}"
            if abs(precision_at_n(random.Random(seed).sample(topk, n), truth) - rand["p"]) > 1e-9:
                return f"playlist {pid[:6]} seed {seed}: the cached random-shortlist score no longer reproduces (library, cards or vibe changed)"
    return None

def make_tokenizer():
    """Token counter from the local model snapshot only (never the hub); None if there is none."""
    from llm import _snapshot_dir
    d = _snapshot_dir()
    if d is None: return None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(d), local_files_only=True)
    except Exception:  # noqa: BLE001 — token counts are exploratory; the run must not fail on them
        return None
    return lambda text: len(tok(text)["input_ids"])

def run(lib, embedder, llm, model_id, seeds, limit, reranker, tokenizer, fake) -> int:
    if fake and "VIBES_DATA" not in os.environ:          # its store rows and pre-registration record would land in the real data/
        print("a fake run needs a throwaway data folder: set VIBES_DATA", flush=True); return 2
    t0 = time.time(); store = DescStore(); k = int(load_config()["k"])
    pids = eligible_playlists(lib)[:limit] if limit else eligible_playlists(lib)
    reason = drift_reason(lib, store, model_id, k, pids, seeds, embedder=embedder, check_cache=not fake)
    if reason: print(f"drift: {reason}; not running", flush=True); return 1
    try:
        desc = describe_library(lib, llm, model_id, store)
        base = run_reconstruction(lib, embedder, llm, model_id, seeds, limit, modes=(PRIMARY,), reranker=reranker, tokenizer=tokenizer)
        withd = run_reconstruction(lib, embedder, llm, model_id, seeds, limit, reranker=reranker, descriptions=desc, tokenizer=tokenizer)
        grid = {"without": recall_grid(lib, embedder, limit=limit), "with": recall_grid(lib, embedder, desc, limit=limit)}
        plain = run_reconstruction(lib, embedder, llm, model_id, seeds, limit, descriptions=desc, picker_plain=True) if arm_due(base, withd) else None
    finally:
        store.add_segment(t0, time.time())
    print("report:", write_desc_report(lib, base, withd, plain, grid, desc, store, model_id, k, fake), flush=True)
    return 0

def _mci(xs, signed=False) -> str:
    lo, hi = bootstrap_ci(xs); f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(float(np.mean(xs)))} [{f.format(lo)}, {f.format(hi)}]"

def _wtl(d) -> str:
    return f"{sum(1 for x in d if x > 1e-9)} / {sum(1 for x in d if abs(x) <= 1e-9)} / {sum(1 for x in d if x < -1e-9)}"

def _topup(recs, cond, label) -> str:
    calls = sum(r.get(f"{PRIMARY}/{cond}_recorded", 0) for r in recs)
    if not calls: return f"Gemma top-up {label}: not recorded."
    songs = sum(r["n"] * r[f"{PRIMARY}/{cond}_recorded"] for r in recs)
    return (f"Gemma top-up {label}: {sum(r[f'{PRIMARY}/{cond}_topped'] for r in recs) / songs:.1%} of picked songs came from the "
            f"rank-order fill-in; no usable answer in {sum(r[f'{PRIMARY}/{cond}_fallbacks'] for r in recs)} of {calls} recorded calls.")

def _versions() -> tuple[str, str]:
    import importlib.metadata
    from llm import _snapshot_dir
    try: mlx = importlib.metadata.version("mlx-lm")
    except importlib.metadata.PackageNotFoundError: mlx = "not installed"
    snap = _snapshot_dir()
    return (snap.name[:12] if snap else "none"), mlx

def write_desc_report(lib, base, withd, plain, grid, desc, store, model_id, k, fake):
    """Anonymised like docs/eval-report.md: P01… only; no names, card text, titles, captions or descriptions."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    docs = ROOT / "docs"; docs.mkdir(exist_ok=True); stem = "eval-descriptions" + ("-fake" if fake else "")
    snap, mlx = _versions(); first = store.get("first_row_at"); n_lib = len(lib.tracks)
    counts = {b: sum(1 for v in desc.values() if v[0] == b) for b in ("song", "artist", "unknown", "failed")}
    col = lambda recs, c: [r[f"{PRIMARY}/{c}"] for r in recs]
    lines = ["# Vibes follow-up: song descriptions", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Model `{model_id}` (snapshot `{snap}`, mlx-lm {mlx}); picker prompt "
             f"`{prompt_hash()}`; describe prompt `{describe_hash()}`; k = {k}; {n_lib} tracks; {len(base)} playlists; metadata-only hold-out.",
             f"Spec commit `{store.get('spec_commit')}`; first description written "
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(float(first))) if first else 'never'}; "
             f"runtime {store.runtime_s() / 3600:.1f} h over all segments.", "",
             "Playlists are anonymised as P01… in the order of `docs/eval-report.md`. No names, card text, titles, captions or descriptions appear here.", "",
             "## Pre-registered hypotheses (spec §3)", "",
             verdict_line("H1 · gemma+desc − gemma, precision@n", h1(base, withd)), "",
             verdict_line(f"H2 · shortlist recall@{k}, with − without descriptions", h2(base, withd)), "",
             "This design detects an H1 effect of about +0.08 with 80% power; smaller real effects usually read as no demonstrated effect. "
             "H1 changes both the shortlist and the cards the picker reads, so it does not say which of the two caused an effect.", "",
             "## Coverage (self-reported by Gemma)", "", "| basis | songs | share of library |", "|---|---|---|"]
    lines += [f"| {b} | {c} | {c / max(1, n_lib):.1%} |" for b, c in counts.items()]
    lines += ["", f"Mean share of shortlisted cards that carry a description: {np.mean(col(withd, 'described')):.1%}.", "",
              "## Conditions (exploratory, uncorrected)", "",
              "Mean precision@n with 95% bootstrap CIs over playlists; differences are paired by playlist. W / T / L counts playlists where adding descriptions won, tied or lost.", "",
              "| condition | without | with | with − without | W / T / L |", "|---|---|---|---|---|"]
    for c in CONDS:
        a, w = col(base, c), col(withd, c); d = [y - x for x, y in zip(a, w)]
        lines.append(f"| {c} | {_mci(a)} | {_mci(w)} | {_mci(d, True)} | {_wtl(d)} |")
    gd = [x - y for x, y in zip(col(withd, "gemma"), col(withd, "embed"))]
    lines += [f"| gemma − embed, both with descriptions | | | {_mci(gd, True)} | {_wtl(gd)} |", "",
              _topup(base, "gemma", "without descriptions"), "", _topup(withd, "gemma", "with descriptions"), "",
              "## Shortlist recall@k (exploratory)", "", "| k | without | with | with − without |", "|---|---|---|---|"]
    for kk in K_GRID:
        d = [y - x for x, y in zip(grid["without"][kk], grid["with"][kk])]
        lines.append(f"| {kk} | {_mci(grid['without'][kk])} | {_mci(grid['with'][kk])} | {_mci(d, True)} |")
    toks = [(b.get("prompt_tokens"), w.get("prompt_tokens")) for b, w in zip(base, withd)]
    lines += ["", ("Mean picker prompt: {:.0f} tokens without descriptions, {:.0f} with.".format(np.mean([t[0] for t in toks]), np.mean([t[1] for t in toks]))
                   if all(a is not None and b is not None for a, b in toks) else "Picker prompt tokens: not counted (no local tokenizer)."), ""]
    if plain:
        pg = col(plain, "gemma-plaincards")
        lines += ["## Conditional arm: description shortlist, plain cards for the picker (exploratory)", "",
                  f"gemma-plaincards {_mci(pg)}; minus gemma without descriptions {_mci([x - y for x, y in zip(pg, col(base, 'gemma'))], True)}; "
                  f"minus gemma+desc {_mci([x - y for x, y in zip(pg, col(withd, 'gemma'))], True)}.", "",
                  _topup(plain, "gemma-plaincards", "with plain cards"), ""]
    else:
        lines += ["Conditional arm (description shortlist, plain cards): not run; it runs only when H1 is not \"help\" and H2 is \"help\".", ""]
    lines += ["## Per playlist", "", f"| id | size | recall@{k} without / with | embed without / with | gemma without / with |", "|---|---|---|---|---|"]
    for i, (b, w) in enumerate(zip(base, withd)):
        lines.append(f"| P{i + 1:02d} | {b['size']} | {b[f'{PRIMARY}/shortlist_recall']:.2f} / {w[f'{PRIMARY}/shortlist_recall']:.2f} | "
                     f"{b[f'{PRIMARY}/embed']:.2f} / {w[f'{PRIMARY}/embed']:.2f} | {b[f'{PRIMARY}/gemma']:.2f} / {w[f'{PRIMARY}/gemma']:.2f} |")
    fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(CONDS))
    for j, (label, recs) in enumerate([("without", base), ("with", withd)]):
        means = [float(np.mean(col(recs, c))) for c in CONDS]; cis = [bootstrap_ci(col(recs, c)) for c in CONDS]
        err = [[m - lo for m, (lo, _) in zip(means, cis)], [hi - m for m, (_, hi) in zip(means, cis)]]
        ax.bar(x + (j - 0.5) * 0.38, means, 0.38, yerr=err, capsize=3, color=COLOUR[label], label=f"{label} descriptions")
    ax.set_xticks(x, CONDS); ax.set_ylim(0, 1); ax.set_ylabel("precision@n"); ax.legend(); ax.set_title("metadata-only hold-out")
    fig.tight_layout(); fig.savefig(docs / f"{stem}.png", dpi=150); plt.close(fig)
    lines += ["", f"![precision@n with and without descriptions]({stem}.png)", ""]
    out = docs / f"{stem}.md"; out.write_text("\n".join(lines)); return out
