"""CLI: vibes "<text>" | vibes vibe <text> | vibes library refresh | vibes descriptions on|off|status | vibes inbox | vibes eval [...] | vibes install"""
from __future__ import annotations
import logging, os, sys, time

SUBCOMMANDS = {"library", "inbox", "eval", "vibe", "install", "descriptions"}
USAGE = 'usage: vibes "<vibe text>" | vibes vibe <text> | vibes library refresh | vibes descriptions on|off|status | vibes inbox | vibes eval [--pilot] [--descriptions] [--limit N] [--seeds 3] [--time-model] | vibes install'
MIN_CHARGER_W = 40           # the eval runner's rule (scripts/eval_on_ac.sh): smaller chargers drain under the model
SKIP_REASONS = {"model_missing": "the model isn't downloaded", "model_busy": "another big model is running"}

def parse_argv(argv: list[str]) -> tuple[str, str]:
    if not argv: return "usage", ""
    if argv[0] in SUBCOMMANDS:
        rest = " ".join(argv[1:]).strip()
        if argv[0] == "vibe": return ("vibe", rest) if rest else ("usage", "")
        return argv[0], rest
    return "vibe", " ".join(argv).strip()

def _services(lib=None):
    from library import load_library
    from llm import MlxLLM
    from shortlist import Embedder
    from spotify_client import SpotipyClient
    from pipeline import Services
    return Services(sp=SpotipyClient(), llm=MlxLLM(), embedder=Embedder(), lib=lib or load_library())

def drain(L, ids: list[str], svc, notify: str, lock=None) -> list[dict]:
    """Process the given request ids in order with one model instance. notify: 'print' | 'push'."""
    from config import load_config
    from llm import ModelBusy
    from pipeline import run_request
    import push
    out = []
    for rid in ids:
        row = L.claim(rid)
        if row is None: continue
        try:
            row = run_request(L, rid, svc)
            if lock: lock.touch()
        except TimeoutError:
            L.fail(rid, "timeout"); row = L.get(rid)
            if notify == "push": push.send(*push.payload_failed("timeout"))
            else: print("vibes: model call timed out", file=sys.stderr)
            if lock: lock.release()
            logging.shutdown(); os._exit(1)
        except ModelBusy as e:
            logging.getLogger("vibes").warning("request %s stopped: %s", rid, e)   # pid and GB only
            L.fail(rid, "model_busy"); row = L.get(rid)
        except Exception as e:  # noqa: BLE001
            http_status = getattr(e, "http_status", None)
            kind = {401: "spotify_auth", 429: "spotify_limited"}.get(http_status, "error")
            # type and status only: str(e) / tracebacks can carry the vibe text or request bodies
            logging.getLogger("vibes").error("request %s failed: %s http_status=%s", rid, type(e).__name__, http_status)
            L.fail(rid, kind); row = L.get(rid)
        out.append(row)
        if row["status"] == "done":
            if notify == "push":
                push.send(*push.payload_ready(row["n_known"] + row["n_new"], row["playlist_url"], load_config()["push_link"]))
            else:
                print(row["playlist_url"])
        elif notify == "push":
            push.send(*push.payload_failed(row["error_kind"] or "error"))
        else:
            print(f"vibes: failed ({row['error_kind']})", file=sys.stderr)
    return out

def cmd_vibe(text: str) -> int:
    from inbox import Lock
    from ledger import Ledger
    from llm import guard_reason
    L = Ledger(); rid = L.enqueue("cli", text)
    reason = guard_reason()
    if reason:
        L.fail(rid, reason)
        print({"model_missing": f"vibes: model not downloaded; run: .venv/bin/hf download mlx-community/gemma-4-31b-it-4bit",
               "model_busy": "vibes: model busy (another MLX job or not enough free memory)"}[reason], file=sys.stderr)
        return 2 if reason == "model_missing" else 3
    lock = Lock()
    if not lock.acquire(): print("vibes: busy", file=sys.stderr); return 3
    try:
        svc = _services()
        if not svc.lib.tracks: print("vibes: library empty; run `vibes library refresh`", file=sys.stderr); L.fail(rid, "no_library"); return 1
        rows = drain(L, [rid], svc, notify="print", lock=lock)
        return 0 if rows and rows[0]["status"] == "done" else 1
    finally:
        lock.release()

def cmd_inbox() -> int:
    import inbox, push
    from ledger import Ledger
    from llm import guard_reason
    inbox.setup_logging(); log = logging.getLogger("vibes")
    L = Ledger()
    if not inbox.Lock().holder_alive():                     # a live holder may still be draining those rows
        stale = L.recover_stale()
        for rid in stale: log.warning("recovered stale running row %s", rid)
        if stale: push.send(*push.payload_failed("timeout"))
    inbox.poll_and_queue(L)
    queued = L.queued_ids(source="imessage")
    if inbox._once_per_hour("heartbeat"): log.info("heartbeat queued=%d", len(queued))
    if not queued: return 0
    lock = inbox.Lock()
    if not lock.acquire(): log.info("lock held; %d queued", len(queued)); return 0
    try:
        reason = guard_reason()
        if reason:
            for rid in queued:
                row = L.get(rid)
                if reason == "model_busy" and row["attempts"] < 2:          # third refusal fails it
                    L.bump_attempts(rid)
                else:
                    L.fail(rid, reason); push.send(*push.payload_failed(reason))
            log.info("model guard: %s", reason); return 0
        todo, dropped = inbox.plan_batch(queued, L.imessage_started_last_hour())
        for rid in dropped: L.fail(rid, "rate_limited")
        if dropped: push.send(*push.payload_failed("rate_limited"))
        if not todo: return 0
        svc = _services()
        if not svc.lib.tracks:
            for rid in todo: L.fail(rid, "no_library")
            push.send(*push.payload_failed("no_library")); return 0
        t0 = time.time(); drain(L, todo, svc, notify="push", lock=lock)
        log.info("drained %d in %.0fs", len(todo), time.time() - t0)
        return 0
    finally:
        lock.release()

def charger_watts() -> int | None:
    """Wattage of the connected charger; None on battery or when pmset can't say."""
    import re, subprocess
    try: out = subprocess.run(["pmset", "-g", "ac"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError): return None
    m = re.search(r"Wattage = (\d+)W", out or "")
    return int(m.group(1)) if m else None

def _describer_llm(lock):
    from llm import MlxLLM
    from pipeline import LockTouchingLLM, TimeoutLLM, MODEL_TIMEOUT_S
    return LockTouchingLLM(TimeoutLLM(MlxLLM(), MODEL_TIMEOUT_S), lock)

def _keep_awake():
    """caffeinate for as long as this process lives, as the eval runner does: describing takes minutes,
    and a long sleep mid-run would let the 2 h lock go stale."""
    import subprocess
    try: return subprocess.Popen(["caffeinate", "-is", "-w", str(os.getpid())])
    except OSError: return None

def _describe_skip_reason() -> str | None:
    import llm
    w = charger_watts()
    if w is None or w < MIN_CHARGER_W: return "not on a 40 W or bigger charger"
    try: reason = llm.guard_reason()
    except Exception: return "couldn't check memory"    # noqa: BLE001
    return SKIP_REASONS.get(reason, reason) if reason else None

def describe_and_embed(lib, embedder) -> int:
    """After a Spotify refresh (live-descriptions spec 2026-11-02 §7): describe new songs when the Mac can
    run the model, then embed the live cards, all under the inbox lock. Prints counts only."""
    import math
    import describe
    from config import load_config
    from inbox import Lock
    from ledger import Ledger
    from library import live_cards
    from llm import MODEL_ID, ModelBusy
    on = load_config().get("descriptions", True)
    have = describe.live_descriptions(MODEL_ID) if on else {}
    unreadable = have is None
    missing = [u for u in lib.tracks if u not in have] if on and not unreadable else []
    lock = Lock()
    if not lock.acquire():
        print("Vibes is busy (a request or an eval is running). Library updated; "
              + (f"{len(missing)} new songs will be described and search updated at the next refresh."
                 if missing else "search will update at the next request."))
        return 0
    rc = 0
    try:
        if unreadable:
            print("The descriptions store can't be read: skipped describing, and search keeps the cards it has."); rc = 1
        elif missing:
            reason = _describe_skip_reason()
            if reason:
                print(f"{len(missing)} new songs not described yet ({reason}); they'll be described at the next refresh.")
            else:
                cap = describe.MAX_REFRESH_BATCHES * describe.BATCH
                minutes = 1 + math.ceil(min(len(missing), cap) / describe.BATCH)
                of = f"{cap} of " if len(missing) > cap else ""
                print(f"Describing {of}{len(missing)} new songs (about {minutes} minutes). "
                      "Texted vibes wait until this finishes.", flush=True)
                stopped = []
                def stop():
                    if Ledger().queued_ids(source="imessage"): stopped.append(True)
                    return bool(stopped)
                awake = _keep_awake()
                try:
                    stored = describe.describe_missing(lib, _describer_llm(lock), MODEL_ID,
                                                       max_batches=describe.MAX_REFRESH_BATCHES, stop=stop)
                except TimeoutError:
                    print("the model call timed out", flush=True); lock.release(); os._exit(1)   # its thread can't be stopped
                except ModelBusy:
                    print("another big model started; stopped describing"); return 1
                except KeyboardInterrupt:
                    lock.release(); os._exit(130)
                except Exception as e:  # noqa: BLE001
                    print(f"describing failed ({type(e).__name__}); finished batches are kept"); rc = 1
                else:
                    left = len(missing) - stored
                    if stopped: print(f"Stopped early so your vibe can run; {left} songs left for the next refresh.")
                    elif left: print(f"described {stored} new songs; {left} left for the next refresh")
                    else: print(f"described {stored} new songs")
                finally:
                    if awake:
                        awake.terminate()
                        try: awake.wait(1)
                        except Exception: pass   # noqa: BLE001 — it also exits on its own with this process
        uris, _texts, _emb, _tag = live_cards(lib, embedder)
        now = describe.live_descriptions(MODEL_ID)
        if now is None: print(f"{len(uris)} cards embedded; search keeps the descriptions it already had")
        else: print(f"{len(uris)} cards embedded; {len(describe.described_uris(lib, now))} songs use descriptions in search")
        return rc
    finally:
        lock.release()

def cmd_library(rest: str) -> int:
    if rest != "refresh": print(USAGE); return 1
    from library import refresh, load_library
    from shortlist import Embedder
    from spotify_client import SpotipyClient
    stats = refresh(SpotipyClient())
    print(f"{stats['tracks']} tracks, {stats['playlists']} playlists")
    return describe_and_embed(load_library(), Embedder())

def cmd_descriptions(rest: str) -> int:
    """Song descriptions in search on/off (live-descriptions spec 2026-11-02 §3). Switching re-embeds the
    changed cards here, under the lock, so the minute it takes never lands inside a texted request."""
    if rest not in ("on", "off", "status"): print(USAGE); return 1
    from config import load_config, save_config
    from describe import described_uris, live_descriptions
    from library import load_library
    from llm import MODEL_ID
    lib = load_library()
    def counts() -> str:
        desc = live_descriptions(MODEL_ID)
        if desc is None: return "Descriptions on, but the descriptions store can't be read; search keeps the cards it has."
        n = len(described_uris(lib, desc))
        return f"Descriptions on: {n:,} songs use them in search, {len(lib.tracks) - n:,} don't."
    if rest == "status":
        print(counts() if load_config().get("descriptions", True) else "Descriptions off."); return 0
    from inbox import Lock
    from library import live_cards
    from shortlist import Embedder
    lock = Lock()
    if not lock.acquire(): print("Vibes is busy right now; try again in a few minutes."); return 3
    try:
        before = load_config()
        save_config({**before, "descriptions": rest == "on", "descriptions_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, stamp=False)
        try:
            tag = live_cards(lib, Embedder())[3]
        except BaseException as e:           # incl. Ctrl-C: the switch and the cards must agree
            save_config(before, stamp=False)
            print(f"Couldn't update search ({type(e).__name__}), so the switch is unchanged.")
            return 130 if isinstance(e, KeyboardInterrupt) else 1
        if tag == "fallback":
            save_config(before, stamp=False)
            print("The descriptions store can't be read, so the switch is unchanged."); return 1
        print(counts() if rest == "on" else "Descriptions off.")
        return 0
    finally:
        lock.release()

def cmd_install() -> int:
    import pathlib, subprocess
    from inbox import plist_text
    from paths import ROOT, LOG_DIR
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "launchd").mkdir(exist_ok=True)
    (ROOT / "launchd" / "com.kern.vibes.inbox.plist").write_text(plist_text())
    dst = pathlib.Path.home() / "Library/LaunchAgents/com.kern.vibes.inbox.plist"
    dst.write_text(plist_text())
    bin_ = pathlib.Path.home() / ".local/bin/vibes"
    bin_.write_text(f'#!/bin/sh\nexec "{ROOT}/.venv/bin/python" "{ROOT}/vibes.py" "$@"\n'); bin_.chmod(0o755)
    uid = os.getuid()
    subprocess.run(["launchctl", "bootout", f"gui/{uid}", str(dst)], capture_output=True)
    r = subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(dst)], capture_output=True, text=True)
    print("launchd:", "loaded" if r.returncode == 0 else r.stderr.strip()); print("cli:", bin_)
    return 0 if r.returncode == 0 else 1

def main(argv=None) -> int:
    cmd, rest = parse_argv(sys.argv[1:] if argv is None else argv)
    if cmd == "usage": print(USAGE); return 1
    if cmd == "vibe": return cmd_vibe(rest)
    if cmd == "library": return cmd_library(rest)
    if cmd == "descriptions": return cmd_descriptions(rest)
    if cmd == "inbox": return cmd_inbox()
    if cmd == "install": return cmd_install()
    if cmd == "eval":
        from evaluate import main as eval_main
        return eval_main(rest.split())
    return 1

if __name__ == "__main__":
    sys.exit(main())
