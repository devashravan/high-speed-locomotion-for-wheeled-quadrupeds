#!/usr/bin/env bash
# Cap-6.0 evaluation (25 Nov, ChatGPT Round 87 item 4): W2A @469 and the calibration map with deploy.yaml lin_vel_x max
# 6.0 (params of pkg_arm20g_395_cap6, which differ from pkg_a20g_c55 only in that value). Waits for e_seeds.sh. Measured
# /93 battery x 3 noise seeds + self-collision + push audit vs @395 cap 6.0 (fin_a20g_c60_n*), and the 100 m dash.
# -> speed/cap6_gate.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/cap6_gate.txt; touch $LOG
until grep -q E_SEEDS_DONE speed/e_seeds.txt 2>/dev/null; do sleep 30; done
for L in w2a_469:ckpt/pkg_w2a_469_c55/model_469_jit.pt cal:ckpt/pkg_a20g_cal/model_395_jit.pt; do
  N=${L%%:*}; P=ckpt/pkg_${N}_c60; mkdir -p $P; cp ${L#*:} $P/; rm -rf $P/params; cp -r ckpt/pkg_arm20g_395_cap6/params $P/
  J=$HOME/claude_stab/$P/$(basename ${L#*:})
  echo "=== $(date +%H:%M) $N cap 6.0" >> $LOG
  bash tools/stance_gate.sh ${N}_c60 $J | grep -E "^stance (s1 official|s1 noisy n=10 mean|E)" >> $LOG 2>&1
  for ns in 0 1 2; do
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh ${N}_c60_n$ns $J 8
    { $PY tools/sweep93.py speed/deva_sweep ${N}_c60_n${ns}_measured; $PY tools/selfcol_pairs.py speed/deva_sweep/${N}_c60_n${ns}_measured | tail -1
      $PY tools/push_audit.py speed/deva_sweep fin_a20g_c60_n${ns}_measured ${N}_c60_n${ns}_measured | tail -2; } >> $LOG 2>&1
  done
done
echo CAP6_DONE >> $LOG
