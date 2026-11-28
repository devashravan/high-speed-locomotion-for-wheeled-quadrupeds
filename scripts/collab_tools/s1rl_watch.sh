#!/usr/bin/env bash
# Arm21S1 checkpoint watcher (26 Nov): for every saved checkpoint of run <name>: 100 m dash at cap 7.0 with the
# policy's own wheel targets (deploy clip 45) and with the 40 rad/s governor, 6 seeds (s0_eval) + gait audit;
# every 50 updates also the turn-in-place gate. -> speed/s1rl_<name>.txt
RN=$1
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; LOG=$H/speed/s1rl_$RN.txt; touch $LOG
RD=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed
cd $H
done_list=$H/speed/s1rl_${RN}_done.txt; touch $done_list
while true; do
  R=$(ls -d $RD/*_$RN 2>/dev/null | tail -1)
  if [ -n "$R" ]; then
    for J in $(ls $R/model_*_jit.pt 2>/dev/null | sort -V); do
      M=$(basename $J | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p"); L=${RN}_$M
      grep -qx "$L" $done_list && continue
      sleep 5
      P=$C/pkg_${L}_c70; mkdir -p $P; cp $J $P/model_jit.pt; rm -rf $P/params; cp -r $C/pkg_w3b_587_c70/params $P/
      G=$C/pkg_${L}_g40_c70; mkdir -p $G; rm -rf $G/params; cp -r $C/pkg_w3b_587_c70/params $G/
      $PY tools/wheel_gov.py $P/model_jit.pt $G/model_jit.pt clip 40 > /dev/null
      { echo "=== $(date +%H:%M) $L dash cap 7 (raw / governed 40)"
        $PY tools/s0_eval.py speed/s1rl ${L}=$P/model_jit.pt ${L}g=$G/model_jit.pt | tail -n +2
        PYTHONPATH=$H $PY tools/gait_audit.py speed/s1rl ${L} ${L}g | tail -n +2
        if [ $(( (M - 620) % 50 )) -lt 25 ]; then
          echo "=== $L turn in place"; PYTHONPATH=$H $PY tools/yaw_gate.py speed/y_gate $L=$P/model_jit.pt | tail -n +2
        fi; } >> $LOG 2>&1
      echo $L >> $done_list
    done
  fi
  grep -q "$RN exit" $H/$RN.log 2>/dev/null && [ -n "$R" ] && [ $(ls $R/model_*_jit.pt | wc -l) -le $(grep -c "^${RN}_" $done_list) ] && break
  sleep 60
done
echo WATCH_DONE >> $LOG
