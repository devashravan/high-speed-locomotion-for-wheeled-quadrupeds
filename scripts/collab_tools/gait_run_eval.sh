#!/usr/bin/env bash
# Mars: per-checkpoint sprint, launch and gait numbers of a Phase4-Gait / Launch run, next to Stab2-250.
# For each label in the list (waits for model_N_jit.pt; ends when the run has ended):
#  1. evaluator, MEASURED leg law, standing 100 m at cmd 6.0, seed 0, with timeseries -> tools/launch_line.py
#     (finish, held speed, t to 2/3/4/5 m/s, launch pitch);
#  2. training sim (measured law, 128 robots all dashing): scripts/gait_train_probe.py, once without payload and
#     once with the env's payload events -> the summary lines.
# Usage: gait_run_eval.sh <run> <fast|stab2|fast70> ["25 50 75 100 125 150 174"]. Log: ~/claude_stab/speed/greval_<run>.txt
set -u
RUN="$1"; BASE="$2"; LIST="${3:-25 50 75 100 125 150 174}"
H="$HOME/claude_stab"; S="$H/speed"; T="$H/tools"; PY="$HOME/venvs/dhav/bin/python"
LOG="$S/greval_$RUN.txt"; touch "$LOG"
REF="$H/ckpt/pkg_stab2_250_cap6/model_250_jit.pt"

dash() {  # <jit> <out dir>: measured 100 m with timeseries, on the CPU
  ( cd "$H/rith" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 "$PY" \
      scripts/eval_scenario_dhav1w.py --policy "$1" --name d --out "$2" --cmd-vel 6.0 0 0 --distance 100 --seed 0 \
      --heading-hold off --leg-curve measured --no-plot > "$2.log" 2>&1 )
}
probe() {  # <jit> <out file> [--payload]
  ( cd "$H" && PYTHONPATH="$H" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 XT_STAGE=5 "$PY" \
      scripts/gait_train_probe.py "$1" --base "$BASE" --envs 128 --steps 600 ${3:-} > "$2" 2>&1 )
}
summary() {  # <probe out file> <tag>
  grep -E "^standing launches|  launch goal|^speed along|^stride quality|^cost magnitudes|^share of substeps|^completed strides|all strides|with a touchdown  |at the commanded|loaded robots|robot-seconds" "$1" \
    | sed "s/^/  [$2] /"
}
# the reference once per base
if [ ! -f "$S/ll_stab2_250/timeseries.npz" ]; then dash "$REF" "$S/ll_stab2_250"; fi
if [ ! -s "$S/probe_stab2_250_$BASE.txt" ]; then probe "$REF" "$S/probe_stab2_250_$BASE.txt"; fi
if [ ! -s "$S/probeP_stab2_250_$BASE.txt" ]; then probe "$REF" "$S/probeP_stab2_250_$BASE.txt" --payload; fi
{ echo "=== $(date +%H:%M) reference Stab2-250 on base $BASE"; "$PY" "$T/launch_line.py" "$S/ll_stab2_250";
  summary "$S/probe_stab2_250_$BASE.txt" "no payload"; summary "$S/probeP_stab2_250_$BASE.txt" "env payload"; } >> "$LOG" 2>&1

for N in $LIST; do
  while true; do
    R=$(ls -d "$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$RUN" 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "$RUN exit" "$H/$RUN.log" 2>/dev/null || ! tmux has-session -t "claude_$RUN" 2>/dev/null; then
      sleep 30
      [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
      echo "=== $(date +%H:%M) $RUN $N: no checkpoint (run ended)" >> "$LOG"; echo GREVAL_DONE >> "$LOG"; exit 0
    fi
    sleep 20
  done
  sleep 10
  J="$R/model_${N}_jit.pt"
  dash "$J" "$S/ll_${RUN}_$N"
  probe "$J" "$S/probe_${RUN}_$N.txt"
  probe "$J" "$S/probeP_${RUN}_$N.txt" --payload
  { echo "=== $(date +%H:%M) $RUN $N"; "$PY" "$T/launch_line.py" "$S/ll_stab2_250" "$S/ll_${RUN}_$N" | tail -2;
    summary "$S/probe_${RUN}_$N.txt" "no payload"; summary "$S/probeP_${RUN}_$N.txt" "env payload"; } >> "$LOG" 2>&1
done
echo GREVAL_DONE >> "$LOG"
