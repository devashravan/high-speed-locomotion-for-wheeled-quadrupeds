#!/usr/bin/env bash
# Mars: gait and launch numbers of a run's checkpoints on the evaluator (teammate A's scripts/stride_diag_dhav1w.py, 100 m
# dash; LINEAR leg law: that harness has no measured curve, so use it to describe the gait, not to time the sprint).
# One line per checkpoint next to Stab2-250 (tools/sd_line.py). Waits for each model_N_jit.pt.
# Usage: gait_eval.sh <run> ["25 50 ... 174"]. Log: ~/claude_stab/speed/gait_<run>.txt
set -u
RUN="$1"; LIST="${2:-25 50 75 100 125 150 174}"
S="$HOME/claude_stab/speed"; T="$HOME/claude_stab/tools"; PY="$HOME/venvs/dhav/bin/python"
LOG="$S/gait_$RUN.txt"; touch "$LOG"
cd "$HOME/claude_stab/rith"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1
DONE=""
for N in $LIST; do
  while true; do
    R=$(ls -d "$HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$RUN" 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "$RUN exit" "$HOME/claude_stab/$RUN.log" 2>/dev/null || grep -q "STOPPED at" "$S/watch_$RUN.txt" 2>/dev/null; then
      sleep 30
      [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
      echo "=== $(date +%H:%M) $RUN $N: no checkpoint (run ended)" >> "$LOG"; exit 0
    fi
    sleep 30
  done
  sleep 15
  "$PY" scripts/stride_diag_dhav1w.py --policy "$R/model_${N}_jit.pt" --label "${RUN}_$N" --only dash \
      --out "$S/sd_${RUN}_$N" > "$S/sd_${RUN}_$N.log" 2>&1
  DONE="$DONE $S/sd_${RUN}_$N"
  { echo "=== $(date +%H:%M) $RUN $N"; "$PY" "$T/sd_line.py" "$S/sd_stab2_250" $DONE; } >> "$LOG" 2>&1
done
