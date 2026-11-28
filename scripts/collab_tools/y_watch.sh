#!/usr/bin/env bash
# Mars: Arm21Y checkpoint evaluation (26 Nov). Baseline W3B-587 first, then every saved checkpoint of y0, y1b, y1a as it
# appears: turn-in-place gate (yaw_gate.py, 6 cases x 2 noisy seeds) + protected 100 m dash at cap 6.0 (launch_eval,
# 6 seeds). Packages use pkg_w3b_587_c60's params (cap 6.0). -> speed/y_gate.txt
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/y_gate.txt; touch $LOG
RD=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed
cd $H
B=$H/ckpt/pkg_w3b_587_c60
if ! grep -q "=== w3b baseline" $LOG; then
  { echo "=== w3b baseline"; PYTHONPATH=$H $PY tools/yaw_gate.py $S/y_gate w3b=$B/model_587_jit.pt; } >> $LOG 2>&1
fi
done_list=$S/y_gate_done.txt; touch $done_list
while true; do
  for RUN in ys ys2 ys3 ys4 ys5; do
    R=$(ls -d $RD/*_$RUN 2>/dev/null | tail -1)
    [ -z "$R" ] && continue
    for J in $(ls $R/model_*_jit.pt 2>/dev/null | sort -V); do
      M=$(basename $J | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p")
      L=${RUN}_$M
      grep -qx "$L" $done_list && continue
      sleep 5
      P=$H/ckpt/pkg_${L}_c60; mkdir -p $P; cp $J $P/; rm -rf $P/params; cp -r $B/params $P/
      { echo "=== $(date +%H:%M) $L yaw"
        PYTHONPATH=$H $PY tools/yaw_gate.py $S/y_gate $L=$P/model_${M}_jit.pt | tail -n +2
        echo "=== $(date +%H:%M) $L dash cap 6.0"
        $PY tools/launch_eval.py $S/y_dash $L=$P/model_${M}_jit.pt | tail -n +2; } >> $LOG 2>&1
      echo $L >> $done_list
    done
  done
  [ -f $S/y_watch_stop ] && break
  sleep 60
done
echo Y_WATCH_DONE >> $LOG
