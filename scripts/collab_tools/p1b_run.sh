#!/usr/bin/env bash
# P1 follow-up (25 Nov): the two most promising hip teachers (r075 = rear k 0.75 / 0.12 rad; r050f = rear 0.5 + front
# 0.25, 0.08 rad) at cap 6.0: stance gate (10 noisy dashes, obstacle wheel gap) + measured /93 battery x 3 noise seeds +
# self-collision + push audit vs W2A cap 6.0. -> speed/p1b_gate.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/p1b_gate.txt; touch $LOG
for L in r075 r050f; do
  J=$HOME/claude_stab/ckpt/pkg_p1_$L/model_jit.pt
  echo "=== $(date +%H:%M) p1_$L cap 6.0" >> $LOG
  bash tools/stance_gate.sh p1_${L}_c60 $J | grep -E "^stance (s1 official|s1 noisy n=10 mean|E)" >> $LOG 2>&1
  for ns in 0 1 2; do
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh p1_${L}_c60_n$ns $J 8
    { $PY tools/sweep93.py speed/deva_sweep p1_${L}_c60_n${ns}_measured; $PY tools/selfcol_pairs.py speed/deva_sweep/p1_${L}_c60_n${ns}_measured | tail -1
      $PY tools/push_audit.py speed/deva_sweep w2a_469_c60_n${ns}_measured p1_${L}_c60_n${ns}_measured | tail -2; } >> $LOG 2>&1
  done
done
echo P1B_DONE >> $LOG
