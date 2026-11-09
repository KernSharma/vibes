#!/bin/bash
# Run `vibes eval` to completion, only while the Mac is on a charger of at least VIBES_MIN_W watts
# (default 40). Every result is cached in data/eval.sqlite, so stopping and restarting loses at most
# the call in flight.
#   - waits for such a charger before starting (on battery the GPU drains ~50 % in about an hour; a
#     20 W phone charger reports "AC Power" but the battery still drains; 45 W held at 4 %);
#   - stops the eval with SIGTERM after 2 min without one (not SIGINT: bash starts background jobs
#     with SIGINT ignored and Python keeps that; the dead pid left in the lock counts as stale);
#   - exit 3 from the eval (lock held, another model job resident, or a network error) → retry in 5 min;
#   - exit 0 → done; anything else → log and give up, so a crash never loops.
# Launch detached:  nohup scripts/eval_on_ac.sh >/dev/null 2>&1 </dev/null & disown
set -u
cd "$(dirname "$0")/.."
LOG="${VIBES_EVAL_LOG:-$HOME/Library/Logs/vibes/eval.log}"
EVAL_CMD="${VIBES_EVAL_CMD:-.venv/bin/python vibes.py eval}"
MIN_W="${VIBES_MIN_W:-40}"
POLL="${VIBES_POLL_S:-30}" GRACE="${VIBES_GRACE_S:-120}" RETRY="${VIBES_RETRY_S:-300}"
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date '+%F %T') [eval_on_ac] $*" >> "$LOG"; }
watts() { pmset -g ac | sed -n 's/^ *Wattage = \([0-9][0-9]*\)W.*/\1/p' | head -1; }
on_power() { local w; w=$(watts); [ -n "$w" ] && [ "$w" -ge "$MIN_W" ]; }

log "runner started (pid $$)"
while true; do
  weak=""
  until on_power; do
    w=$(watts)
    if [ -n "$w" ] && [ "$w" != "$weak" ]; then log "charger is $w W, below $MIN_W W: waiting"; weak=$w; fi
    sleep "$POLL"
  done
  log "on a $(watts) W charger: starting eval"
  $EVAL_CMD >> "$LOG" 2>&1 < /dev/null &
  pid=$! stopped=""
  caffeinate -is -w "$pid" &               # no sleep while the eval runs; none while waiting on battery
  while kill -0 "$pid" 2>/dev/null; do
    if ! on_power; then
      sleep "$GRACE"
      if ! on_power && kill -0 "$pid" 2>/dev/null; then
        log "no charger of $MIN_W W or more for ${GRACE}s: stopping eval (resumable)"; kill -TERM "$pid"; stopped=1
      fi
    fi
    sleep "$POLL"
  done
  wait "$pid"; rc=$?
  log "eval exited rc=$rc"
  if [ -n "$stopped" ]; then continue; fi
  if [ "$rc" -eq 0 ]; then log "eval complete"; exit 0; fi
  if [ "$rc" -ne 3 ]; then log "eval failed (rc=$rc); not retrying"; exit "$rc"; fi
  sleep "$RETRY"
done
