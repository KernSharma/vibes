"""Pilot (choose k), playlist reconstruction (5.1), discovery (5.2), report + chart."""
from __future__ import annotations
import argparse, hashlib, json, os, random, re, signal, sqlite3, sys, time
import numpy as np
from config import load_config, save_config
from library import Library, load_library
from paths import data_dir, ROOT
from picker import pick, prompt_hash, N_KNOWN, build_user, SYSTEM as PICK_SYSTEM
from shortlist import card_text, shortlist, CARD_SCHEMA_VERSION, RERANK_MODEL
from discover import discover, repeated_artists
from pipeline import LockTouchingLLM

DEFAULT_RE = [re.compile(r"^My playlist #\d+$", re.I), re.compile(r"^New Playlist$", re.I), re.compile(r"^[.#\d\s]*$")]
DEFAULT_EXACT = {"Podcasts"}          # the owner's own skips live in data/config.json "eval_skip_playlists"
K_GRID = [50, 100, 150, 200, 300]
PRIMARY = "metadata-only"                  # gemma runs only here: as-deployed leaks through missing fields (spec 5.1)
COND_ORDER = ["random-shortlist", "embed", "rerank", "cue", "gemma", "oracle"]
LABEL = {"cue": "missing-field cue"}
LEAK_NOTE = ("Gemma is not run in this mode. A song I never liked is in the library only because some playlist holds it, "
             "so a card with no playlists and no liked date belongs to the hidden playlist: the mode leaks. "
             "The missing-field cue row is a no-model picker that takes those cards first, then fills in shortlist order.")

def is_default_name(name: str) -> bool:
    n = name.strip()
    return n in DEFAULT_EXACT or n in load_config().get("eval_skip_playlists", ()) or any(r.match(n) for r in DEFAULT_RE)

def eligible_playlists(lib: Library, min_size=10) -> list[str]:
    return sorted(p for p in lib.user_playlist_ids()
                  if len(lib.members[p]) >= min_size and not is_default_name(lib.playlists[p][0]))

def holdout_cards(lib: Library, held: str | None, mode: str, descriptions: dict | None = None):
    """mode: metadata-only (no in: field), as-deployed (only held name removed), none (all names).
    descriptions: {uri: (basis, desc)} for the cards (follow-up spec 2026-10-26)."""
    uris, texts = [], []
    exclude = {held} if (held and mode == "as-deployed") else set()
    for uri, t in lib.tracks.items():
        names = [] if mode == "metadata-only" else lib.playlists_of(uri, exclude=exclude)
        cap, _ = lib.ig.get(uri, ("", 0))
        uris.append(uri); texts.append(card_text(t, names, lib.genres_of(uri), lib.liked_year(uri), cap,
                                                 descriptions.get(uri) if descriptions else None))
    return uris, texts

def precision_at_n(picked: list[str], truth: set[str]) -> float:
    return sum(1 for u in picked if u in truth) / len(picked) if picked else 0.0
def oracle_at_n(topk: list[str], playlist: set[str], n: int) -> float:
    return min(n, sum(1 for u in topk if u in playlist)) / n
def bootstrap_ci(xs, seed=0, iters=10000, alpha=0.05):
    xs = np.asarray(xs, float); rng = np.random.default_rng(seed)
    if len(xs) == 0: return (float("nan"), float("nan"))
    means = rng.choice(xs, size=(iters, len(xs)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
def max_jaccard(s: set[str], others: list[set[str]]) -> float:
    return max((len(s & o) / len(s | o) for o in others if s | o), default=0.0)
def missing_field_cue(lib, held, topk: list[str], n: int) -> list[str]:
    """The as-deployed leak as a picker: never-liked songs in no other playlist first, then shortlist order."""
    bare = [u for u in topk if not lib.liked_year(u) and not lib.playlists_of(u, exclude={held})]
    return (bare + [u for u in topk if u not in set(bare)])[:n]
def same_artist_search(picked_tracks, sp, visible: set[str], k: int = 10) -> list[str]:
    """Discovery baseline: per artist of the picks, in pick order, the first artist-filtered search result
    outside the visible library. Skips the artists the gemma proposer is told to avoid, so both draw on the same artists."""
    avoid = repeated_artists([t.artist_names for t in picked_tracks]); seen, out = set(), []
    for t in picked_tracks:
        for aid, name in t.artists:
            if len(out) >= k: return out
            if aid in seen or name in avoid: continue
            seen.add(aid)
            for c in sp.artist_tracks(aid, name):
                if c.uri not in visible and c.uri not in out: out.append(c.uri); break
    return out

def cache_key(condition, playlist_id, seed, model_id, phash, schema, holdout, k) -> str:
    return hashlib.sha256("|".join(map(str, [condition, playlist_id, seed, model_id, phash, schema, holdout, k])).encode()).hexdigest()

class EvalDB:
    def __init__(self):
        self.conn = sqlite3.connect(data_dir() / "eval.sqlite")
        self.conn.execute("CREATE TABLE IF NOT EXISTS results(key TEXT PRIMARY KEY, condition TEXT, playlist_id TEXT, seed INT, holdout TEXT, json TEXT, at REAL)")
    def get(self, key):
        r = self.conn.execute("SELECT json FROM results WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else None
    def put(self, key, obj, **meta):
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?,?,?,?)",
                              (key, meta.get("condition"), meta.get("playlist_id"), meta.get("seed"), meta.get("holdout"), json.dumps(obj), time.time()))

class Embeds:
    """Embeds card sets once per (mode, held) and caches in memory; metadata-only is shared."""
    def __init__(self, lib, embedder, descriptions=None):
        self.lib, self.emb, self.desc, self.cache = lib, embedder, descriptions, {}
    def get(self, held, mode):
        key = (None if mode == "metadata-only" else held, mode) if mode != "none" else (None, "none")
        if key not in self.cache:
            uris, texts = holdout_cards(self.lib, held, mode, self.desc)
            self.cache[key] = (uris, texts, self.emb(texts))
        return self.cache[key]

def vibe_of(lib, pid):
    name, desc = lib.playlists[pid]
    return f"{name}. {desc}".strip(". ") if desc else name

def recall_grid(lib, embedder, descriptions=None, limit=0) -> dict[int, list[float]]:
    """Metadata-only shortlist recall@k per eligible playlist, for every k in K_GRID. Writes nothing."""
    E = Embeds(lib, embedder, descriptions); rows = {k: [] for k in K_GRID}
    pids = eligible_playlists(lib)[:limit] if limit else eligible_playlists(lib)
    for pid in pids:
        uris, _texts, emb = E.get(pid, PRIMARY); truth = set(lib.members[pid])
        ranked = [u for u, _ in shortlist(embedder([vibe_of(lib, pid)])[0], uris, emb, max(K_GRID))]
        for k in K_GRID: rows[k].append(sum(1 for u in ranked[:k] if u in truth) / len(truth))
    return rows

def run_pilot(lib, embedder, time_model=False):
    E = Embeds(lib, embedder); rows = recall_grid(lib, embedder)
    means = {k: float(np.mean(v)) if v else 0.0 for k, v in rows.items()}
    best = min(k for k in K_GRID if means[k] >= means[max(K_GRID)] - 0.05)
    cfg = load_config(); save_config({**cfg, "k": best, "source": "pilot"})
    uris, texts, _ = E.get(None, "metadata-only")
    sample = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts[:best]))
    tokens = None
    try:
        from transformers import AutoTokenizer
        from llm import _snapshot_dir
        tok = AutoTokenizer.from_pretrained(str(_snapshot_dir())); tokens = len(tok(sample)["input_ids"])
    except Exception: pass
    timing = None
    if time_model:
        from llm import MlxLLM
        t0 = time.time(); MlxLLM().complete("Reply with JSON only.", sample[:20000] + "\n\nReply {\"ok\":true}", max_tokens=20, temperature=0, seed=0)
        timing = round(time.time() - t0, 1)
    out = {"recall_at_k": means, "k": best, "prompt_tokens_at_k": tokens, "timed_call_s": timing}
    (data_dir() / "pilot.json").write_text(json.dumps(out, indent=1)); return out

def run_reconstruction(lib, embedder, llm, model_id, seeds, limit, modes=("metadata-only", "as-deployed"), reranker=None,
                       descriptions=None, picker_plain=False, tokenizer=None):
    """descriptions (follow-up spec 2026-10-26 §6): {uri: (basis, desc)} on the cards; metadata-only only,
    under its own cache-key schema. picker_plain: description shortlist, plain cards for the picker
    (condition gemma-plaincards). tokenizer: text -> tokens for each playlist's seed-0 picker prompt."""
    cfg = load_config(); k = int(cfg["k"]); db = EvalDB(); E = Embeds(lib, embedder, descriptions); ph = prompt_hash()
    schema = CARD_SCHEMA_VERSION
    if descriptions is not None:
        from describe import describe_hash, content_hash
        modes, schema = (PRIMARY,), f"{CARD_SCHEMA_VERSION}+desc-{describe_hash()}-{content_hash(descriptions)}"
    gemma = "gemma-plaincards" if picker_plain else "gemma"
    pids = eligible_playlists(lib)[:limit] if limit else eligible_playlists(lib)
    others = {p: set(lib.members[p]) for p in lib.user_playlist_ids()}
    per = []
    for pid in pids:
        truth = set(lib.members[pid]); n = min(len(truth), 20); vibe = vibe_of(lib, pid)
        rec = {"pid": pid, "size": len(truth), "n": n, "artists": len({a for u in truth for a, _ in lib.tracks[u].artists}),
               "max_jaccard": max_jaccard(truth, [s for p, s in others.items() if p != pid])}
        for mode in modes:
            uris, texts, emb = E.get(pid, mode); v = embedder([vibe])[0]
            ranked = shortlist(v, uris, emb, k); topk = [u for u, _ in ranked]; text_of = dict(zip(uris, texts))
            picker_text = dict(zip(*holdout_cards(lib, pid, mode))) if picker_plain else text_of
            rec[f"{mode}/shortlist_recall"] = sum(1 for u in topk if u in truth) / len(truth)
            rec[f"{mode}/oracle"] = oracle_at_n(topk, truth, n)
            rec[f"{mode}/embed"] = precision_at_n(topk[:n], truth)
            if descriptions is not None:
                rec[f"{mode}/described"] = sum(1 for u in topk if descriptions.get(u, ("", ""))[0] in ("song", "artist")) / len(topk)
            if tokenizer is not None and mode == PRIMARY:
                rec["prompt_tokens"] = tokenizer(PICK_SYSTEM + "\n" + build_user(vibe, [(u, picker_text[u], s) for u, s in ranked], 0, n))
            if reranker is not None and not picker_plain:
                order = np.argsort(-np.asarray(reranker(vibe, [text_of[u] for u in topk])), kind="stable")
                rec[f"{mode}/rerank"] = precision_at_n([topk[i] for i in order[:n]], truth)
            if mode != PRIMARY: rec[f"{mode}/cue"] = precision_at_n(missing_field_cue(lib, pid, topk, n), truth)
            conds = (gemma,) if picker_plain else ("random-shortlist", "gemma") if mode == PRIMARY else ("random-shortlist",)
            for cond in conds:
                vals, topped, fallbacks, recorded = [], 0, 0, 0
                for seed in range(seeds):
                    key = cache_key(cond, pid, seed, model_id, ph, schema, mode, k)
                    hit = db.get(key)
                    if hit is None:
                        extra = {}
                        if cond == "random-shortlist":
                            picked = random.Random(seed).sample(topk, n)
                        else:
                            cards = [(u, picker_text[u], s) for u, s in ranked]
                            res = pick(vibe, cards, llm, seed=seed, n=n)
                            picked = [u for u, _ in res.picks]; extra = {"topped": res.topped_up, "fallback": bool(res.fallback)}
                        hit = {"p": precision_at_n(picked, truth), "r": sum(1 for u in picked if u in truth) / len(truth), **extra}
                        db.put(key, hit, condition=cond, playlist_id=pid, seed=seed, holdout=mode)
                    vals.append(hit["p"])
                    if "topped" in hit: topped += hit["topped"]; fallbacks += hit["fallback"]; recorded += 1
                rec[f"{mode}/{cond}"] = float(np.mean(vals)); rec[f"{mode}/{cond}_sd"] = float(np.std(vals))
                if cond != "random-shortlist": rec.update({f"{mode}/{cond}_topped": topped, f"{mode}/{cond}_fallbacks": fallbacks, f"{mode}/{cond}_recorded": recorded})
        per.append(rec); print(f"  {pid[:6]} size={len(truth)} " + " ".join(
            f"{m[:4]}:" + ",".join(f"{c[0]}={rec[f'{m}/{c}']:.2f}" for c in ("gemma", "rerank", "embed", "oracle") if f"{m}/{c}" in rec) for m in modes), flush=True)
    return per

def run_discovery(lib, embedder, llm, sp, model_id, hiding_seeds, limit):
    cfg = load_config(); k = int(cfg["k"]); db = EvalDB(); ph = prompt_hash()
    liked = sorted(lib.liked_at); out = []
    for hs in range(hiding_seeds):
        rng = random.Random(hs); hidden = set(rng.sample(liked, int(0.2 * len(liked))))
        vis_lib = Library(tracks={u: t for u, t in lib.tracks.items() if u not in hidden}, liked_at={u: a for u, a in lib.liked_at.items() if u not in hidden},
                          playlists=lib.playlists, kind=lib.kind, members={p: [u for u in us if u not in hidden] for p, us in lib.members.items()},
                          genres=lib.genres, ig=lib.ig)
        uris, texts = holdout_cards(vis_lib, None, "none"); emb = embedder(texts); text_of = dict(zip(uris, texts)); visible = set(uris)
        # eligibility judged on the FULL library, sampled with a fresh Random so hiding cannot shift the sample
        elig = eligible_playlists(lib); sample = random.Random(hs).sample(sorted(elig), min(10, len(elig)))[:limit or None]
        for pid in sample:
            vibe = vibe_of(lib, pid); v = embedder([vibe])[0]
            ranked = shortlist(v, uris, emb, k); cards = [(u, text_of[u], s) for u, s in ranked]
            key = cache_key("discovery", pid, hs, model_id, ph, CARD_SCHEMA_VERSION, "none", k)
            hit = db.get(key)
            if hit is None:
                picks = pick(vibe, cards, llm, seed=hs, n=N_KNOWN)
                finds = discover(vibe, [(u, text_of[u]) for u, _ in picks.picks], [lib.tracks[u].artist_names for u, _ in picks.picks],
                                 visible, llm, sp, seed=hs, n=10, proposals=10)
                g = [u for u, _ in finds][:10]
                base = same_artist_search([lib.tracks[u] for u, _ in picks.picks], sp, visible)
                hit = {"gemma_hits": sum(1 for u in g if u in hidden), "gemma_n": len(g),
                       "base_hits": sum(1 for u in base if u in hidden), "base_n": len(base)}
                db.put(key, hit, condition="discovery", playlist_id=pid, seed=hs, holdout="none")
            out.append({"pid": pid, "hiding_seed": hs, "hidden": len(hidden), "frac_hidden": len(hidden) / max(1, len(lib.tracks)), **hit})
            print(f"  disc {pid[:6]} seed={hs} gemma={hit['gemma_hits']}/{hit['gemma_n']} base={hit['base_hits']}/{hit['base_n']}", flush=True)
    return out

def write_report(lib, pilot, recon, disc, model_id, runtime_s, disc_error=None):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cfg = load_config(); docs = ROOT / "docs"; docs.mkdir(exist_ok=True)
    modes = ["metadata-only", "as-deployed"]
    has = lambda mode, c: bool(recon) and f"{mode}/{c}" in recon[0]
    lines = ["# Vibes eval report", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Model `{model_id}`, prompt hash `{prompt_hash()}`, k = {cfg['k']} ({cfg['source']}), card schema v{CARD_SCHEMA_VERSION}."
             + (f" Re-ranker `{RERANK_MODEL}` (cross-encoder over the same shortlist, no LLM)." if has(PRIMARY, "rerank") else ""),
             f"Library: {len(lib.tracks)} tracks, {len(lib.user_playlist_ids())} user playlists, {len(recon)} eligible for reconstruction. Runtime {runtime_s/60:.0f} min.",
             f"Artists with genres: {sum(1 for g in lib.genres.values() if g)} of {len(lib.genres)} (Spotify returns none to this app, so the genre exclusion pre-filter is inactive and cards carry no genres).",
             "", "Playlists are anonymised as P01…; no names, descriptions, track titles or captions appear here.", ""]
    if pilot: lines += ["## Pilot: shortlist recall@k (metadata-only)", "", "| k | mean recall |", "|---|---|"] + [f"| {k} | {v:.3f} |" for k, v in pilot["recall_at_k"].items()] + [f"", f"Chosen k = {pilot['k']}; prompt ≈ {pilot.get('prompt_tokens_at_k')} tokens; timed model call: {pilot.get('timed_call_s')} s.", ""]
    if recon:
        lines += ["## 5.1 Playlist reconstruction — precision@n (n = min(size, 20))", "",
                  "Unit of analysis is the playlist; seeds averaged within playlist; 95% bootstrap CI over playlists (10k resamples). With ~25 playlists the CIs are wide.", ""]
        for mode in modes:
            conds = [c for c in COND_ORDER if has(mode, c)]
            lines += [f"### Hold-out: {mode}", ""] + ([LEAK_NOTE, ""] if mode != PRIMARY else []) + ["| condition | mean | 95% CI |", "|---|---|---|"]
            for c in conds:
                xs = [r[f"{mode}/{c}"] for r in recon]; lo, hi = bootstrap_ci(xs)
                lines.append(f"| {LABEL.get(c, c)} | {np.mean(xs):.3f} | [{lo:.3f}, {hi:.3f}] |")
            for a, b in [("gemma", "embed"), ("gemma", "rerank"), ("rerank", "embed"), ("oracle", "embed")]:
                if a in conds and b in conds:
                    d = [r[f"{mode}/{a}"] - r[f"{mode}/{b}"] for r in recon]; lo, hi = bootstrap_ci(d)
                    lines.append(f"| {a} − {b} (paired) | {np.mean(d):+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
            sr = np.mean([r[f"{mode}/shortlist_recall"] for r in recon])
            lines += ["", f"Shortlist recall@k (ceiling context): {sr:.3f}. Playlists with oracle < 0.2: {sum(1 for r in recon if r[f'{mode}/oracle'] < 0.2)}; "
                      f"where embed already equals oracle: {sum(1 for r in recon if r[f'{mode}/oracle'] - r[f'{mode}/embed'] <= 1e-9)}.", ""]
            if "gemma" not in conds: continue
            d = [r[f"{mode}/gemma"] - r[f"{mode}/embed"] for r in recon]; sd = np.mean([r[f"{mode}/gemma_sd"] for r in recon])
            lines += [f"Gemma vs embed, per playlist: {sum(1 for x in d if x > 1e-9)} wins, {sum(1 for x in d if abs(x) <= 1e-9)} ties, "
                      f"{sum(1 for x in d if x < -1e-9)} losses. Mean within-playlist seed SD for gemma: {sd:.3f}.", ""]
            calls = sum(r[f"{mode}/gemma_recorded"] for r in recon); songs = sum(r["n"] * r[f"{mode}/gemma_recorded"] for r in recon)
            lines += [f"Gemma top-up: {sum(r[f'{mode}/gemma_topped'] for r in recon) / songs:.1%} of picked songs came from the rank-order fill-in "
                      f"(an embed-like share of the gemma score); no usable answer in {sum(r[f'{mode}/gemma_fallbacks'] for r in recon)} of {calls} calls. "
                      "Counted over calls recorded after 2026-10-22; earlier cached results lack the field." if calls else
                      "Gemma top-up: not recorded for these cached results.", ""]
        cols = {m: [c for c in ("gemma", "rerank", "embed", "cue", "oracle") if has(m, c)] for m in modes}
        lines += ["### Per playlist", "", "| id | size | artists | max Jaccard | " + " | ".join(f"{m[:4]} {' / '.join(cols[m])}" for m in modes) + " |", "|---|---|---|---|" + "---|" * len(modes)]
        for i, r in enumerate(recon):
            lines.append(f"| P{i+1:02d} | {r['size']} | {r['artists']} | {r['max_jaccard']:.2f} | " + " | ".join(" / ".join(f"{r[f'{m}/{c}']:.2f}" for c in cols[m]) for m in modes) + " |")
        lines.append("")
        colour = {"random-shortlist": "#999", "embed": "#6a8caf", "rerank": "#7a9e7e", "cue": "#b9a44c", "gemma": "#c2714f", "oracle": "#444"}
        fig, axes = plt.subplots(1, len(modes), figsize=(6 * len(modes), 4), sharey=True)
        for ax, mode in zip(np.atleast_1d(axes), modes):
            conds = [c for c in COND_ORDER if has(mode, c)]
            means = [np.mean([r[f"{mode}/{c}"] for r in recon]) for c in conds]
            cis = [bootstrap_ci([r[f"{mode}/{c}"] for r in recon]) for c in conds]
            err = [[m - lo for m, (lo, _) in zip(means, cis)], [hi - m for m, (_, hi) in zip(means, cis)]]
            ax.bar([LABEL.get(c, c) for c in conds], means, yerr=err, capsize=4, color=[colour[c] for c in conds]); ax.set_title(mode); ax.set_ylim(0, 1); ax.set_ylabel("precision@n")
            ax.tick_params(axis="x", labelrotation=20)
        fig.tight_layout(); fig.savefig(docs / "eval-reconstruction.png", dpi=150); plt.close(fig)
        lines += ["![reconstruction](eval-reconstruction.png)", ""]
    if disc_error:
        lines += [f"## 5.2 Discovery — not run ({disc_error})", "", "Reconstruction above is complete and cached; rerun `vibes eval` to retry discovery.", ""]
    if disc:
        by = {}
        for r in disc: by.setdefault(r["pid"], []).append(r)          # a playlist can be sampled under several hiding seeds
        g = [np.mean([r["gemma_hits"] for r in rs]) for rs in by.values()]; b = [np.mean([r["base_hits"] for r in rs]) for rs in by.values()]
        d = [x - y for x, y in zip(g, b)]; lg, bg, ld = bootstrap_ci(g), bootstrap_ci(b), bootstrap_ci(d)
        lines += ["## 5.2 Discovery — hits@10 among hidden liked songs", "",
                  f"{len(disc)} (playlist, hiding-seed) runs over {len(by)} playlists; runs are averaged within playlist and the 95% bootstrap CI is over playlists. "
                  f"A run with no candidates counts as 0 hits ({sum(1 for r in disc if not r['gemma_n'])} for gemma, {sum(1 for r in disc if not r['base_n'])} for the baseline). "
                  f"Fraction of tracks hidden ≈ {np.mean([r['frac_hidden'] for r in disc]):.2f}.", "",
                  "| condition | mean hits@10 | 95% CI | mean candidates |", "|---|---|---|---|",
                  f"| gemma new finds | {np.mean(g):.2f} | [{lg[0]:.2f}, {lg[1]:.2f}] | {np.mean([r['gemma_n'] for r in disc]):.1f} |",
                  f"| same-artist-search | {np.mean(b):.2f} | [{bg[0]:.2f}, {bg[1]:.2f}] | {np.mean([r['base_n'] for r in disc]):.1f} |",
                  f"| gemma − same-artist-search (paired by playlist) | {np.mean(d):+.2f} | [{ld[0]:+.2f}, {ld[1]:+.2f}] | |", "",
                  "Baseline: for each artist of the gemma picks that gemma's proposer may use (artists on more than one pick are off limits to both), "
                  "the first track Spotify search returns for that artist that is not in the visible library. The spec's top-tracks endpoint is 403 for this app "
                  "and tracks carry no popularity, so search order stands in for popularity. Both sides match exact track ids, so another release of a hidden song counts as a miss.", ""]
    (docs / "eval-report.md").write_text("\n".join(lines)); return docs / "eval-report.md"

class _FakeEvalLLM:
    """--fake: a description per song for describe prompts, one pick and no finds otherwise."""
    def complete(self, system, user, **kw):
        from describe import SYSTEM as DESCRIBE
        if system == DESCRIBE:
            n = len(re.findall(r"(?m)^\d+\. ", user.split("Songs:\n", 1)[1]))
            return json.dumps({"d": [{"n": i, "basis": "song", "desc": "fake"} for i in range(1, n + 1)]})
        return '{"title":"t","picks":[{"n":1,"why":""}],"finds":[]}'

def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="vibes eval")
    ap.add_argument("--pilot", action="store_true"); ap.add_argument("--time-model", action="store_true")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--skip-discovery", action="store_true"); ap.add_argument("--fake", action="store_true", help="smoke: FakeLLM/FakeSpotify instead of real")
    ap.add_argument("--descriptions", action="store_true", help="song-descriptions follow-up (spec 2026-10-26)")
    a = ap.parse_args(argv)
    if a.descriptions:
        os.environ["HF_HUB_OFFLINE"] = "1"                      # model, embedder, re-ranker: local cache only
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143)) # the charger runner stops us with TERM: unwind, so the
                                                                # segment is recorded and the lock released
    from shortlist import Embedder, Reranker
    import inbox
    lib = load_library(); embedder = Embedder(); t0 = time.time()
    if not lib.tracks: print("library empty; run `vibes library refresh`"); return 1
    uses_model = not a.fake and (a.time_model or not a.pilot)
    lock = None
    if uses_model:                                   # same lock and guards as the request path
        from llm import guard_reason
        lock = inbox.Lock()
        if not lock.acquire(): print("busy"); return 3
        reason = guard_reason()
        if reason: lock.release(); print(f"cannot run: {reason}"); return 3
    try:
        if a.pilot:
            print(json.dumps(run_pilot(lib, embedder, time_model=a.time_model), indent=1)); return 0
        if a.fake:
            from models import FakeLLM, FakeSpotify
            llm = _FakeEvalLLM(); sp = FakeSpotify(); model_id = "fake"
        else:
            from llm import MlxLLM
            from spotify_client import SpotipyClient
            llm, sp, model_id = LockTouchingLLM(MlxLLM(), lock), SpotipyClient(), __import__("llm").MODEL_ID
        if a.descriptions:
            import eval_desc
            return eval_desc.run(lib, embedder, llm, model_id, a.seeds, a.limit, Reranker(),
                                 None if a.fake else eval_desc.make_tokenizer(), a.fake)
        pilot = json.loads((data_dir() / "pilot.json").read_text()) if (data_dir() / "pilot.json").exists() else None
        recon = run_reconstruction(lib, embedder, llm, model_id, a.seeds, a.limit, reranker=Reranker())
        disc, disc_error, transient = [], None, False
        if not a.skip_discovery:
            from requests.exceptions import ConnectionError as NetDown, Timeout
            try: disc = run_discovery(lib, embedder, llm, sp, model_id, 3, a.limit)
            except __import__("llm").ModelBusy: raise
            except Exception as e:  # noqa: BLE001 — hours of reconstruction must still produce a report
                disc_error = f"{type(e).__name__} {getattr(e, 'http_status', '') or ''}".strip()
                transient = isinstance(e, (NetDown, Timeout))      # Spotify timed out at 04:09 on Oct 24
                print(f"discovery failed: {disc_error}; writing the reconstruction report", flush=True)
        print("report:", write_report(lib, pilot, recon, disc, model_id, time.time() - t0, disc_error))
        if transient: print("network error: rerun `vibes eval` to resume from the cache", flush=True); return 3
        return 1 if disc_error else 0
    except __import__("llm").ModelBusy as e:          # exit frees our 18 GB at once; results so far are cached
        print(f"stopped: {e}; rerun `vibes eval` to resume from the cache", flush=True); return 3
    finally:
        if lock: lock.release()
