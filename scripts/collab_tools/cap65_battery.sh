#!/usr/bin/env bash
# Cap-6.5 batteries (25 Nov, the team lead): W3A @528 first, then Arm20g @395 for comparison; deploy.yaml lin_vel_x max 6.5
# (packages pkg_capup_*_c65), measured /93 x 3 noise seeds + self-collision + push audit vs W2A cap 6.0. -> speed/cap65_gate.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/cap65_gate.txt; touch $LOG
for N in w3a a395; do
  J=$HOME/claude_stab/ckpt/pkg_capup_${N}_c65/model_jit.pt
  echo "=== $(date +%H:%M) $N cap 6.5 ($(grep -A2 'lin_vel_x' ckpt/pkg_capup_${N}_c65/params/deploy.yaml | tail -1))" >> $LOG
  for ns in 0 1 2; do
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh ${N}_c65_n$ns $J 8
    { $PY tools/sweep93.py speed/deva_sweep ${N}_c65_n${ns}_measured; $PY tools/selfcol_pairs.py speed/deva_sweep/${N}_c65_n${ns}_measured | tail -1
      $PY tools/case_peaks.py speed/deva_sweep/${N}_c65_n${ns}_measured 1 | sed -n '2p;$p'; } >> $LOG 2>&1
  done
done
echo CAP65_DONE >> $LOG
