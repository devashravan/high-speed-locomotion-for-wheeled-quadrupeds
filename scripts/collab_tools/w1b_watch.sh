#!/usr/bin/env bash
# Mars: W1b evaluation (25 Nov). Everything at declared cap 5.5 (params from ckpt/pkg_a20g_c55), judge-style evaluator.
#  0) wheel-gap gate (stance_gate.sh: flat cruise gap + obstacle wheel-centre min) for the parents @395 and s0w1 @594
#  1) w1b at 670 and 720: package + tracking sweep
#  2) w1b final: package + tracking sweep + wheel-gap gate + measured /93 battery x 3 noise seeds + self-collision pairs
# -> speed/w1b_gate.txt
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/w1b_gate.txt; touch $LOG
RD=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed
cd $H
{ echo "=== $(date +%H:%M) wheel gap a20g_c55"; bash tools/stance_gate.sh a20g_c55 $H/ckpt/pkg_a20g_c55/model_395_jit.pt | grep "^stance"; } >> $LOG 2>&1
{ echo "=== $(date +%H:%M) wheel gap s0w1_594"; bash tools/stance_gate.sh s0w1_594 $H/ckpt/pkg_s0w1_594_c55/model_594_jit.pt | grep "^stance"; } >> $LOG 2>&1
for N in 670 720 final; do
  while true; do
    R=$(ls -d $RD/*_w1b 2>/dev/null | tail -1)
    if [ -n "$R" ]; then
      if [ $N = final ]; then
        grep -q "w1b exit" $H/w1b.log 2>/dev/null && { M=$(ls $R | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p" | sort -n | tail -1); break; }
      elif [ -f $R/model_${N}_jit.pt ]; then M=$N; break; fi
    fi
    sleep 30
  done
  sleep 5
  L=w1b_$M; P=$H/ckpt/pkg_${L}_c55; mkdir -p $P; cp $R/model_${M}_jit.pt $R/model_${M}.pt $P/
  cp -r $H/ckpt/pkg_a20g_c55/params $P/
  { echo "=== $(date +%H:%M) $L"
    $PY tools/speed_sweep.py $S/s0_sweep $L=$P/model_${M}_jit.pt
    if [ $N = final ]; then
      echo "=== $(date +%H:%M) wheel gap $L"; bash tools/stance_gate.sh $L $P/model_${M}_jit.pt | grep "^stance"
      for ns in 0 1 2; do
        XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh ${L}_c55_n$ns $P/model_${M}_jit.pt 6
        $PY tools/sweep93.py speed/deva_sweep ${L}_c55_n${ns}_measured | head -1
        $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_c55_n${ns}_measured | tail -1
      done
    fi; } >> $LOG 2>&1
done
echo W1B_WATCH_DONE >> $LOG
