#!/usr/bin/env bash
# TQ1 checkpoint watcher (26 Nov): per checkpoint of run <name>: 100 m dash cap 7 (6 seeds, judge evaluator, measured
# legs) + gait audit, REQUESTED-torque compliance in the team lead's eval (measured legs, vx 5 / 6 / 7), and every 20 updates
# the turn-in-place gate. -> speed/tq1_<name>.txt
RN=$1
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; LOG=$H/speed/tq1_$RN.txt; touch $LOG
RD=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed
cd $H
done_list=$H/speed/tq1_${RN}_done.txt; touch $done_list
while true; do
  R=$(ls -d $RD/*_$RN 2>/dev/null | tail -1)
  if [ -n "$R" ]; then
    for J in $(ls $R/model_*_jit.pt 2>/dev/null | sort -V); do
      M=$(basename $J | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p"); L=${RN}_$M
      grep -qx "$L" $done_list && continue
      sleep 5
      P=$C/pkg_${L}_c70; mkdir -p $P; cp $J $P/model_jit.pt; rm -rf $P/params; cp -r $C/pkg_w3b_587_c70/params $P/
      { echo "=== $(date +%H:%M) $L dash cap 7"
        $PY tools/s0_eval.py speed/tq1 ${L}=$P/model_jit.pt | tail -n +2
        PYTHONPATH=$H $PY tools/gait_audit.py speed/tq1 ${L} | tail -n +2
        echo "--- $L requested torque >= 95 % (measured legs)"
        bash evalhs/run_hs.sh $L $P/model_jit.pt 5.0 6.0 7.0
        $PY evalhs/over95_table.py speed/hs_measured $L | tail -n +2
        if [ $(( (M - 620) % 20 )) -lt 10 ]; then
          echo "=== $L turn in place"; PYTHONPATH=$H $PY tools/yaw_gate.py speed/y_gate $L=$P/model_jit.pt | tail -n +2
        fi; } >> $LOG 2>&1
      echo $L >> $done_list
    done
  fi
  grep -q "$RN exit" $H/$RN.log 2>/dev/null && [ -n "$R" ] && [ $(ls $R/model_*_jit.pt | wc -l) -le $(grep -c "^${RN}_" $done_list) ] && break
  sleep 60
done
echo WATCH_DONE >> $LOG
