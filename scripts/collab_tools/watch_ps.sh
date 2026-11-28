#!/usr/bin/env bash
# watch_ps.sh <run_suffix> [every=150] [jobs=2]: run ps_suite.sh on every checkpoint N (N % every == 0)
# of the newest own-fast run named *_<run_suffix>; one summary line per checkpoint in
# collab/speed/watch_ps_<suffix>.txt. Stops when a file collab/STOP_watch_<suffix> exists.
set -u
S="$1"; E="${2:-150}"; J="${3:-2}"
LOG="/d/inter iit/collab/speed/watch_ps_$S.txt"
while [ ! -f "/d/inter iit/collab/STOP_watch_$S" ]; do
  R=$(ls -d "/d/inter iit/own-fast/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$S" 2>/dev/null | tail -1)
  if [ -n "$R" ]; then
    for f in "$R"/model_*_jit.pt; do
      [ -f "$f" ] || continue
      N=$(basename "$f" | sed 's/model_\([0-9]*\)_jit.pt/\1/')
      [ "$N" -gt 0 ] && [ $((N % E)) -eq 0 ] || continue
      O="/d/inter iit/collab/speed/ps_${S}_$N"
      [ -f "$O/DONE" ] && continue
      W=$(cygpath -m "$f")
      PS_SCREEN="${PS_SCREEN:-}" bash "/d/inter iit/collab/tools/ps_suite.sh" "$W" "$(cygpath -m "$O")" 6.0 "$J" > "$O.txt" 2>&1
      touch "$O/DONE"
      echo "$(date +%H:%M) $S $N $(grep GATE "$O.txt") | $(grep -E '^flat_lin ' "$O.txt" | awk '{print $7, $9}')" >> "$LOG"
    done
  fi
  sleep 60
done
