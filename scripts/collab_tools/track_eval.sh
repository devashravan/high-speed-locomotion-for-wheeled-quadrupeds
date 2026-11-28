#!/usr/bin/env bash
# Mars: forward command tracking of a run's checkpoints on the evaluator (measured leg law, CPU).
# For each label: constant forward commands 3.5 / 4.0 / 4.5 / 5.0 / 5.5 / 6.0 m/s for 9 s from standing, unloaded
# and with 10 kg centred on top, plus two switches to 4.5 m/s (from 3.0 and from 6.0); tools/track_table.py
# prints the speed held over seconds 4-8 of each scored command and fails a load on any invalid case.
# Usage: track_eval.sh <run> ["25 50 75 100 125 150 174"]    (waits for each model_N_jit.pt; ends with the run)
#        track_eval.sh --jit <label> <policy_jit.pt>          (one policy, e.g. the reference)
# Log: ~/claude_stab/speed/track_<run>.txt
set -u
H="$HOME/claude_stab"; S="$H/speed"; T="$H/tools"; PY="$HOME/venvs/dhav/bin/python"
one() {  # <label> <jit>  -> one table line; every case in a FRESH directory (Codex round 49)
  local lab="$1" jit c t
  jit="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"       # the evaluator runs from its own directory
  ev() {  # <out dir> <evaluator args...>
    local out="$1"; shift
    rm -rf "$out" "$out.log"
    ( cd "$H/rith" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 "$PY"         scripts/eval_scenario_dhav1w.py --policy "$jit" --name d --out "$out" --seed 0 --heading-hold off         --leg-curve measured --no-plot "$@" > "$out.log" 2>&1 ) &
  }
  for c in 3.5 4.0 4.5 5.0 5.5 6.0; do
    t=${c/./}
    ev "$S/trk_${lab}_u_$t" --cmd-vel $c 0 0 --duration 9
    ev "$S/trk_${lab}_p_$t" --cmd-vel $c 0 0 --duration 9 --payload-kg 10 --com-shift 0 0 0.14
  done
  # approach dependence (Codex round 48): 4.5 m/s reached from 3.0 and from 6.0
  ev "$S/trk_${lab}_u_s3" --cmd-schedule 0:3,0,0 5:4.5,0,0 --ramp-s 0 --duration 14
  ev "$S/trk_${lab}_u_s6" --cmd-schedule 0:6,0,0 6:4.5,0,0 --ramp-s 0 --duration 15
  ev "$S/trk_${lab}_p_s3" --cmd-schedule 0:3,0,0 5:4.5,0,0 --ramp-s 0 --duration 14 --payload-kg 10 --com-shift 0 0 0.14
  ev "$S/trk_${lab}_p_s6" --cmd-schedule 0:6,0,0 6:4.5,0,0 --ramp-s 0 --duration 15 --payload-kg 10 --com-shift 0 0 0.14
  wait
  "$PY" "$T/track_table.py" "$lab" "$S/trk_${lab}"
}
if [ "$1" = "--jit" ]; then one "$2" "$3"; exit 0; fi
RUN="$1"; LIST="${2:-25 50 75 100 125 150 174}"
LOG="$S/track_$RUN.txt"; touch "$LOG"
for N in $LIST; do
  while true; do
    R=$(ls -d "$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$RUN" 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "$RUN exit" "$H/$RUN.log" 2>/dev/null || ! tmux has-session -t "claude_$RUN" 2>/dev/null; then
      sleep 30
      [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
      echo "TRACK_DONE (no checkpoint $N)" >> "$LOG"; exit 0
    fi
    sleep 20
  done
  sleep 5
  one "${RUN}_$N" "$R/model_${N}_jit.pt" >> "$LOG" 2>&1
done
echo TRACK_DONE >> "$LOG"
