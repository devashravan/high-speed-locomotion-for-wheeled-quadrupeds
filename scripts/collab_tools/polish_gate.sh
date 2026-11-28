#!/usr/bin/env bash
# Mars: Codex r37 gates for the checkpoints of a polish run, against Stab2-250. For each N in LIST (waits for
# model_N_jit.pt; gives up on a checkpoint the watcher's stop made impossible):
#  (a) rubric audits, measured law, seeds 0-2: step commands (with the rolling-launch cases), 0.5 s and 1.0 s
#      command ramps  -> deploy_audit.py with the provisional thresholds, next to the same audits of Stab2-250;
#  (b) loaded sweeps on both uneven decks, seeds 200-209 -> load_gate.py (per-cell non-regression).
# Usage: polish_gate.sh <run> [list="50 74"] [jobs=14]. Log: ~/claude_stab/speed/gate_<run>.txt
set -u
RUN="$1"; LIST="${2:-50 74}"; J="${3:-14}"
S="$HOME/claude_stab/speed"; T="$HOME/claude_stab/tools"; PY="$HOME/venvs/dhav/bin/python"
BASE_GATE="$S/gate_stab2_250"; LOG="$S/gate_$RUN.txt"; touch "$LOG"
for N in $LIST; do
  while true; do
    R=$(ls -d "$HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$RUN" 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "STOPPED at" "$S/watch_$RUN.txt" 2>/dev/null; then
      AT=$(grep -o 'STOPPED at [0-9]*' "$S/watch_$RUN.txt" | tail -1 | awk '{print $3}')
      [ "${AT:-0}" -lt "$N" ] && { echo "=== $(date +%H:%M) $RUN $N: skipped (run stopped at $AT)" >> "$LOG"; exit 0; }
    fi
    grep -q "$RUN exit" "$HOME/claude_stab/$RUN.log" 2>/dev/null && [ ! -f "$R/model_${N}_jit.pt" ] && \
      { echo "=== $(date +%H:%M) $RUN $N: skipped (training ended without it)" >> "$LOG"; exit 0; }
    sleep 30
  done
  sleep 20                                                     # let the export finish writing
  P="$R/model_${N}_jit.pt"; A="$S/audit_${RUN}_$N"
  bash "$T/deploy_audit.sh" "$P" "$A" measured "$J" > "$A.txt" 2>&1
  AUD_EXTRA="--ramp-s 0.5" bash "$T/deploy_audit.sh" "$P" "${A}_ramp05" measured "$J" > "${A}_ramp05.txt" 2>&1
  AUD_EXTRA="--ramp-s 1.0" bash "$T/deploy_audit.sh" "$P" "${A}_ramp10" measured "$J" > "${A}_ramp10.txt" 2>&1
  {
    echo "=== $(date +%H:%M) $RUN $N AUDIT (step | 0.5 s ramp | 1.0 s ramp; base = Stab2-250, cand = $RUN $N)"
    ( cd "$S" && "$PY" "$T/deploy_audit.py" audit_stab2_250 "audit_${RUN}_$N" audit_stab2_250_ramp05 \
        "audit_${RUN}_${N}_ramp05" audit_stab2_250_ramp10 "audit_${RUN}_${N}_ramp10" )
  } >> "$LOG" 2>&1
  bash "$T/load_gate.sh" "$P" "$S/gate_${RUN}_$N" "$J" > /dev/null 2>&1
  { echo "=== $(date +%H:%M) $RUN $N LOAD"; "$PY" "$T/load_gate.py" "$BASE_GATE" "$S/gate_${RUN}_$N"; } >> "$LOG" 2>&1
  echo "=== $(date +%H:%M) $RUN $N DONE" >> "$LOG"
done
