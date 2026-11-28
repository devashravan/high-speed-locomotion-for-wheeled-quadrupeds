#!/usr/bin/env bash
# Mars: Arm21 checkpoint evaluation (ChatGPT Round 68). For each run (args, default "a21ctl a21l") and labels 420 / 445 / 494
# (25 / 50 / 100 updates from Arm20g @395): package (params from the Arm20g package, cap 6 unchanged) and run a21_eval.py
# (launch + stance, noisy). At 494 also the full measured /93 sweep and self-collision pairs.
# Usage: a21_watch.sh [runs...]   -> speed/a21_gate.txt, speed/a21_eval/
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/a21_gate.txt; touch $LOG
cd $H
RUNS=${@:-"a21ctl a21l"}
for N in 420 445 494; do
  for RN in $RUNS; do
    while true; do
      R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN 2>/dev/null | tail -1)
      [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
      [ -f $H/STOP_a21_watch ] && { echo "A21_WATCH_STOPPED" >> $LOG; exit 0; }
      sleep 30
    done
    sleep 5
    L=${RN}_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/
    cp -r $H/ckpt/pkg_arm20g_395_cap6/params $P/
    { echo "=== $(date +%H:%M) $L"
      $PY tools/a21_eval.py $S/a21_eval $L=$P/model_${N}_jit.pt
      if [ $N = 494 ]; then
        LAW=measured bash tools/deva_sweep.sh ${L} $P/model_${N}_jit.pt 6
        $PY tools/sweep93.py speed/deva_sweep ${L}_measured | head -1
        $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_measured | tail -2
      fi; } >> $LOG 2>&1
  done
done
echo A21_WATCH_DONE >> $LOG
