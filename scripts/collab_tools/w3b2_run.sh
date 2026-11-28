#!/usr/bin/env bash
# W3B-2 (26 Nov, ChatGPT Round 89): front-wheel launch position sweep on W3A @528 + W3B-1 rear 0.25 (no training).
# Front-forward boundary -80 / -60 / -40 mm (gain 0.4 / 0.5 / 0.6, cap 30 / 45 / 60 mm), launch window only.
# Launch comparison vs W3A and W3B-1 r25, then groups D,E x 3 noise seeds. Cap 6.0. -> speed/w3b2_gate.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/w3b2_gate.txt; S=ckpt/pkg_w3a_528_c60
mk() { P=ckpt/pkg_w3b2_$1; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/; $PY tools/w3b2_teacher.py $S/model_528_jit.pt $P/model_jit.pt $2 $3 $4 2>&1 | grep -v "^\s*$" | tail -1 >> $LOG; }
echo "=== $(date +%H:%M) build" >> $LOG
mk x80 -0.08 0.4 0.03
mk x60 -0.06 0.5 0.045
mk x40 -0.04 0.6 0.06
A="w3a=$HOME/claude_stab/$S/model_528_jit.pt w3b1_r25=$HOME/claude_stab/ckpt/pkg_w3b1_r25/model_jit.pt"
for L in x80 x60 x40; do A="$A w3b2_$L=$HOME/claude_stab/ckpt/pkg_w3b2_$L/model_jit.pt"; done
echo "=== $(date +%H:%M) launch / dash" >> $LOG; $PY tools/launch_eval.py speed/launch_teach $A >> $LOG 2>&1
for L in x80 x60 x40; do
  J=$HOME/claude_stab/ckpt/pkg_w3b2_$L/model_jit.pt
  for ns in 0 1 2; do
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh w3b2_${L}_DE_n$ns $J 8 D,E
    { $PY tools/sweep93.py speed/deva_sweep w3b2_${L}_DE_n${ns}_measured | head -1
      $PY tools/selfcol_pairs.py speed/deva_sweep/w3b2_${L}_DE_n${ns}_measured | tail -1
      $PY tools/push_audit.py speed/deva_sweep w3b1_r25_DE_n${ns}_measured w3b2_${L}_DE_n${ns}_measured | tail -2; } >> $LOG 2>&1
  done
done
echo W3B2_DONE >> $LOG
