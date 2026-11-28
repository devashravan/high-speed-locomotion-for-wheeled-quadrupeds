#!/usr/bin/env bash
# Objective A1 checkpoint watcher: per checkpoint jit of run <name>: 100 m dash at cap 7 (6 seeds, per-seed peaks) and
# the stop check (dash + 3 pushes, derating off / STRONG 0.05 rad kp x0.1). For the last checkpoint also the tracking
# sweep and the turn-in-place gate. Reference (frozen wrapper s15): peak 6.16 / held 6.03 / 17.74 s, near stop 2.8 %,
# strong derating dash held 5.73, 0 falls. -> speed/a1_<name>.txt
RN=$1
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; LOG=$H/speed/a1_$RN.txt; touch $LOG
RD=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed
cd $H
done_list=$H/speed/a1_${RN}_done.txt; touch $done_list
ev() {  # ev <label> <jit>
  { echo "=== $(date +%H:%M) $1 dash cap 7"
    $PY tools/s0_eval.py speed/a1_s0 $1=$2 2>/dev/null | tail -n +2
    $PY tools/peak_seeds.py speed/a1_s0 $1 | tail -n +2
    XT_CASES=dash0,push3 XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=10 $PY tools/stop_eval.py speed/a1_stops $1=$2 2>/dev/null \
      | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}'; } >> $LOG 2>&1
}
while true; do
  R=$(ls -d $RD/*_$RN 2>/dev/null | tail -1)
  if [ -n "$R" ]; then
    for J in $(ls $R/model_*_jit.pt 2>/dev/null | sort -V); do
      M=$(basename $J | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p"); L=${RN}_$M
      grep -qx "$L" $done_list && continue
      # XT_A1_EVERY=N: test only every N-th update (counted from 620) and the final checkpoint (number ending in 9)
      if [ -n "${XT_A1_EVERY:-}" ] && [ $(( (M - 620) % XT_A1_EVERY )) -ne 0 ] && [ $(( M % 10 )) -ne 9 ] && [ "$M" != "${XT_A1_LAST:-}" ]; then
        echo $L >> $done_list; continue
      fi
      sleep 5
      P=$C/pkg_${L}_c70; mkdir -p $P; cp $J $P/model_jit.pt; rm -rf $P/params; cp -r $C/pkg_ys3_c70/params $P/
      ev $L $P/model_jit.pt
      echo $L >> $done_list
    done
  fi
  if grep -q "$RN exit" $H/$RN.log 2>/dev/null && [ -n "$R" ] && [ $(ls $R/model_*_jit.pt | wc -l) -le $(grep -c "^${RN}_" $done_list) ]; then
    L=$(tail -1 $done_list); P=$C/pkg_${L}_c70
    { echo "=== $(date +%H:%M) $L tracking"
      $PY tools/speed_sweep.py speed/s0_sweep $L=$P/model_jit.pt 2>/dev/null | cut -c1-30
      echo "=== $(date +%H:%M) $L turn in place"
      PYTHONPATH=$H $PY tools/yaw_gate.py speed/y_gate $L=$P/model_jit.pt 2>/dev/null; } >> $LOG 2>&1
    break
  fi
  sleep 30
done
echo WATCH_DONE >> $LOG
