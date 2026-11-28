#!/usr/bin/env bash
# R3D1 checkpoint watcher (26 Nov, ChatGPT Round 100 report table): for every saved checkpoint of run <name>:
#  100 m dash at cap 7.0, 6 seeds (s0_eval) + FK gait audit, and the evaluator force-flight / landing / stance / gap
#  sweep at fixed 6.5 and 7.0 m/s, 2 seeds (a21_eval XT_A21_FIX). -> speed/r3d1_<name>.txt
RN=$1
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; LOG=$H/speed/r3d1_$RN.txt; touch $LOG
RD=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed
cd $H
done_list=$H/speed/r3d1_${RN}_done.txt; touch $done_list
while true; do
  R=$(ls -d $RD/*_$RN 2>/dev/null | tail -1)
  if [ -n "$R" ]; then
    for J in $(ls $R/model_*_jit.pt 2>/dev/null | sort -V); do
      M=$(basename $J | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p"); L=${RN}_$M
      grep -qx "$L" $done_list && continue
      sleep 5
      P=$C/pkg_${L}_c70; mkdir -p $P; cp $J $P/model_jit.pt; rm -rf $P/params; cp -r $C/pkg_w3b_587_c70/params $P/
      { echo "=== $(date +%H:%M) $L dash cap 7"
        $PY tools/s0_eval.py speed/r3d1 ${L}=$P/model_jit.pt | tail -n +2
        PYTHONPATH=$H $PY tools/gait_audit.py speed/r3d1 ${L} | tail -n +2
        echo "--- $L fixed 6.5 / 7.0 (force flight, landing x mg, stance ms, gap mm)"
        XT_A21_FIX=6.5,7.0 $PY tools/a21_eval.py speed/r3d1_fix ${L}=$P/model_jit.pt > /dev/null 2>&1
        $PY tools/r3_fix_table.py speed/r3d1_fix/summary_${L}.json $L
      } >> $LOG 2>&1
      echo $L >> $done_list
    done
  fi
  grep -q "$RN exit" $H/$RN.log 2>/dev/null && [ -n "$R" ] && [ $(ls $R/model_*_jit.pt | wc -l) -le $(grep -c "^${RN}_" $done_list) ] && break
  sleep 60
done
echo WATCH_DONE >> $LOG
