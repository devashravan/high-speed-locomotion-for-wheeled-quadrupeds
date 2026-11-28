#!/usr/bin/env bash
# Mars: Step 0 + W1 evaluation (25 Nov). All at declared cap 5.5 (params from ckpt/pkg_a20g_c55), judge-style evaluator.
# 1) baseline Arm20g @395 tracking sweep; 2) per run (s0w1, s0ctl) at 495 and the final checkpoint: package + tracking sweep;
# 3) at the final checkpoint: measured /93 battery (noise seed 0) + self-collision pairs.  -> speed/s0_gate.txt
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/s0_gate.txt; touch $LOG
RD=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed
cd $H
until grep -q CHAIN55B_DONE $S/deploy_matrix55b.log 2>/dev/null; do sleep 30; done
{ echo "=== $(date +%H:%M) baseline a20g_c55"; $PY tools/speed_sweep.py $S/s0_sweep a20g_c55=$H/ckpt/pkg_a20g_c55/model_395_jit.pt; } >> $LOG 2>&1
for RN in s0w1 s0ctl; do
  for N in 495 final; do
    while true; do
      R=$(ls -d $RD/*_$RN 2>/dev/null | tail -1)
      if [ -n "$R" ]; then
        if [ $N = final ]; then
          grep -q "$RN exit" $H/$RN.log 2>/dev/null && { M=$(ls $R | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p" | sort -n | tail -1); break; }
        elif [ -f $R/model_${N}_jit.pt ]; then M=$N; break; fi
      fi
      sleep 30
    done
    sleep 5
    L=${RN}_$M; P=$H/ckpt/pkg_${L}_c55; mkdir -p $P; cp $R/model_${M}_jit.pt $R/model_${M}.pt $P/
    cp -r $H/ckpt/pkg_a20g_c55/params $P/
    { echo "=== $(date +%H:%M) $L"
      $PY tools/speed_sweep.py $S/s0_sweep $L=$P/model_${M}_jit.pt
      if [ $N = final ]; then
        XARGS="--obs-noise 1 --noise-seed 0" LAW=measured bash tools/deva_sweep.sh ${L}_c55_n0 $P/model_${M}_jit.pt 6
        $PY tools/sweep93.py speed/deva_sweep ${L}_c55_n0_measured | head -1
        $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_c55_n0_measured | tail -2
      fi; } >> $LOG 2>&1
  done
done
echo S0_WATCH_DONE >> $LOG
