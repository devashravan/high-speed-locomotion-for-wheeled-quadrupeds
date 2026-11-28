#!/usr/bin/env bash
# Mars: Codex r35 load gate for every checkpoint N in LIST of run RUN, against the base gate dir.
# Usage: gate_loop.sh <run> <base_gate_dir> [list="50 100 150 200"] [jobs=12]. Log: ~/claude_stab/speed/gate_<run>.txt
set -u
RUN="$1"; BASE="$2"; LIST="${3:-50 100 150 200}"; J="${4:-12}"
S="$HOME/claude_stab/speed"; T="$HOME/claude_stab/tools"; PY="$HOME/venvs/dhav/bin/python"
LOG="$S/gate_$RUN.txt"; touch "$LOG"
until [ -f "$S/gate_stab2_250.txt" ] && grep -q "^bumps:" "$S/gate_stab2_250.txt"; do sleep 30; done   # base first
for N in $LIST; do
  while true; do
    R=$(ls -d "$HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$RUN" 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    [ -f "$HOME/claude_stab/STOP_watch_$RUN" ] && grep -q "STOPPED at" "$S/watch_$RUN.txt" 2>/dev/null && \
      [ "$(grep -o 'STOPPED at [0-9]*' "$S/watch_$RUN.txt" | awk '{print $3}')" -lt "$N" ] && exit 0
    sleep 60
  done
  sleep 20                                                     # let the export finish writing
  bash "$T/load_gate.sh" "$R/model_${N}_jit.pt" "$S/gate_${RUN}_$N" "$J" > /dev/null 2>&1
  { echo "=== $(date +%H:%M) $RUN $N"; "$PY" "$T/load_gate.py" "$BASE" "$S/gate_${RUN}_$N"; } >> "$LOG" 2>&1
done
