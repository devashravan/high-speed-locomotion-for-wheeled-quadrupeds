#!/usr/bin/env bash
# Batteries for the combined posture teacher cb_r050f (hip rear 0.5 + front 0.25, launch both07) and launch-only both07,
# cap 6.0, measured /93 x 3 noise seeds + self-collision + push audit vs W2A + obstacle wheel gap. -> speed/cb_gate.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/cb_gate.txt; touch $LOG
X=rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml
for L in cb_r050f lt_both07; do
  J=$HOME/claude_stab/ckpt/pkg_$L/model_jit.pt
  echo "=== $(date +%H:%M) $L cap 6.0" >> $LOG
  for ns in 0 1 2; do
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh ${L}_c60_n$ns $J 8
    { $PY tools/sweep93.py speed/deva_sweep ${L}_c60_n${ns}_measured; $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_c60_n${ns}_measured | tail -1
      $PY tools/push_audit.py speed/deva_sweep w2a_469_c60_n${ns}_measured ${L}_c60_n${ns}_measured | tail -2
      printf "obstacle wheel-centre min (noisy E) "; $PY tools/wheel_gap.py $X speed/deva_sweep/${L}_c60_n${ns}_measured/E/* | awk '{for(i=1;i<=NF;i++) if($i=="min") print $(i+1)}' | sort -n | head -1; } >> $LOG 2>&1
  done
done
echo CB_DONE >> $LOG
