#!/usr/bin/env bash
# Mars: screen every checkpoint N (N % every == 0, N > 0) of ~/claude_stab run *_<suffix> with ps_suite.sh.
# Usage: watch_ps_mars.sh <run_suffix> [every=150] [jobs=14] ; stop: touch ~/claude_stab/STOP_watch_<suffix>
set -u
S="$1"; E="${2:-150}"; J="${3:-14}"
export PS_PY="$HOME/venvs/dhav/bin/python" PS_RITH="$HOME/claude_stab/rith" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUTF8=1
LOG="$HOME/claude_stab/speed/watch_ps_$S.txt"; touch "$LOG"
while [ ! -f "$HOME/claude_stab/STOP_watch_$S" ]; do
  R=$(ls -d "$HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$S" 2>/dev/null | tail -1)
  if [ -n "$R" ]; then
    for f in $(ls "$R"/model_*_jit.pt 2>/dev/null | sort -t_ -k2 -n); do
      N=$(basename "$f" | sed 's/model_\([0-9]*\)_jit.pt/\1/')
      [ "$N" -gt 0 ] && [ $((N % E)) -eq 0 ] || continue
      O="$HOME/claude_stab/speed/ps_${S}_$N"
      [ -f "$O/DONE" ] && continue
      PS_SCREEN="${PS_SCREEN:-}" bash "$HOME/claude_stab/tools/ps_suite.sh" "$f" "$O" 6.0 "$J" > "$O.txt" 2>&1
      touch "$O/DONE"
      echo "$(date +%H:%M) $S $N $(grep GATE "$O.txt") | $(grep -E '^flat_lin ' "$O.txt" | awk '{print $7, $9}') $(grep -E '^flat_meas ' "$O.txt" | awk '{print $7}')" >> "$LOG"
    done
  fi
  sleep 60
done
