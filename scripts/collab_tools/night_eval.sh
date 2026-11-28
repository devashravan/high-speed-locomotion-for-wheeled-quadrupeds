#!/usr/bin/env bash
# Mars (CPU, at most NE_JOBS=4 evaluator processes): per-checkpoint check of a run, measured leg law, seed 0,
# every policy packaged with Stab2-250's params (forward limit 6.0):
#   dash   standing 100 m at 6.0, no heading hold                 (the sprint)
#   y7     10 kg at whole-robot COM (0, +7, +14) cm, no hold       (the roll-over found 24 Nov)
#   c77    10 kg at (+7, +7, +14) cm, no hold
#   step   10 cm steps, line hold                                  (same-side wheel clearance)
# Usage: night_eval.sh <run> "<labels>"          waits for each model_N_jit.pt, ends with the run
# Log: ~/claude_stab/speed/night_<run>.txt (one tools/clearance_table.py line per case)
set -u
H=$HOME/claude_stab; S=$H/speed; T=$H/tools; PY=$HOME/venvs/dhav/bin/python; JOBS=${NE_JOBS:-4}
RUN="$1"; LIST="$2"; LOG=$S/night_$RUN.txt; touch $LOG
REF=$H/ckpt/pkg_stab2_250_cap6
ev() {  # <out> <jit> <args...>
  local out="$1" j="$2"; shift 2
  rm -rf "$out" "$out.log"
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$j" --name n --out "$out" --seed 0 --cmd-vel 6.0 0 0 --distance 100 \
      --leg-curve measured --no-plot --no-timeseries "$@" > "$out.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
}
for N in $LIST; do
  while true; do
    R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RUN 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "$RUN exit" $H/$RUN.log 2>/dev/null; then
      sleep 20; [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
      echo "NIGHT_DONE (no checkpoint $N)" >> $LOG; exit 0
    fi
    sleep 20
  done
  sleep 5
  P=$H/ckpt/pkg_${RUN}_${N}_cap6; mkdir -p $P && cp $R/model_${N}_jit.pt $P/ && rm -rf $P/params && cp -r $REF/params $P/
  J=$P/model_${N}_jit.pt; O=$S/ne_${RUN}_$N
  ev ${O}_dash $J --heading-hold off
  ev ${O}_y7 $J --heading-hold off --payload-kg 10 --com-shift 0 0.07 0.14
  ev ${O}_c77 $J --heading-hold off --payload-kg 10 --com-shift 0.07 0.07 0.14
  ev ${O}_step $J --heading-hold line --terrain step --terrain-height 0.10
  wait
  { echo "=== $(date +%H:%M) $RUN $N"; $PY $T/clearance_table.py ${O}_dash ${O}_y7 ${O}_c77 ${O}_step; } >> $LOG 2>&1
done
echo NIGHT_DONE >> $LOG
