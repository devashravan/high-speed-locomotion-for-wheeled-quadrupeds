#!/usr/bin/env bash
# Mars: W3A evaluation (25 Nov), all at declared cap 6.0 (params of pkg_w2a_469_c60). Checkpoints 490, 510 and the final:
# package + launch comparison + posture sweep + tracking sweep; final also stance gate + measured /93 battery x 3 seeds
# + self-collision + push audit vs W2A. -> speed/w3a_gate.txt
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/w3a_gate.txt; touch $LOG
RD=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed
cd $H
for N in 490 510 final; do
  while true; do
    R=$(ls -d $RD/*_w3a 2>/dev/null | tail -1)
    if [ -n "$R" ]; then
      if [ $N = final ]; then
        grep -q "w3a exit" $H/w3a.log 2>/dev/null && { M=$(ls $R | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p" | sort -n | tail -1); break; }
      elif [ -f $R/model_${N}_jit.pt ]; then M=$N; break; fi
    fi
    sleep 30
  done
  sleep 5
  L=w3a_$M; P=$H/ckpt/pkg_${L}_c60; mkdir -p $P; cp $R/model_${M}_jit.pt $R/model_${M}.pt $P/
  rm -rf $P/params; cp -r $H/ckpt/pkg_w2a_469_c60/params $P/
  J=$P/model_${M}_jit.pt
  { echo "=== $(date +%H:%M) $L launch"
    $PY tools/launch_eval.py $S/launch_teach none=$H/ckpt/pkg_lt_none/model_jit.pt cb_r050f=$H/ckpt/pkg_cb_r050f/model_jit.pt $L=$J
    echo "=== $(date +%H:%M) $L posture"
    $PY tools/p1_sweep.py $S/p1 w2a=$H/ckpt/pkg_w2a_469_c60/model_469_jit.pt cb_r050f=$H/ckpt/pkg_cb_r050f/model_jit.pt $L=$J
    echo "=== $(date +%H:%M) $L tracking"
    $PY tools/speed_sweep.py $S/s0_sweep $L=$J
    if [ $N = final ]; then
      echo "=== $(date +%H:%M) wheel gap $L"; bash tools/stance_gate.sh ${L}_c60 $J | grep "^stance"
      for ns in 0 1 2; do
        XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh ${L}_c60_n$ns $J 8
        $PY tools/sweep93.py speed/deva_sweep ${L}_c60_n${ns}_measured
        $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_c60_n${ns}_measured | tail -1
        $PY tools/push_audit.py speed/deva_sweep w2a_469_c60_n${ns}_measured ${L}_c60_n${ns}_measured | tail -2
      done
    fi; } >> $LOG 2>&1
done
echo W3A_WATCH_DONE >> $LOG
