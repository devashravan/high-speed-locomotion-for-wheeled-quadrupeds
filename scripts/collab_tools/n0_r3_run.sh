#!/usr/bin/env bash
# ChatGPT Round 98 diagnostics, no training (26 Nov):
#  N0: YS3-620 (cap 7) with Gaussian action noise std 0 / 0.06 / 0.12 / 0.18 / 0.236 on top of the evaluator sensor noise
#  R: Robust3 under the measured law, original and moderated (all x0.90, x0.85, legs x0.90)
# 100 m dash, 6 seeds (s0_eval) + gait audit + slip audit -> speed/n0.txt, speed/r3mod.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
J=$C/pkg_ys3_620_c60/model_620_jit.pt
A=""
for v in 0.06 0.12 0.18 0.236; do
  T=n$(echo $v | tr -d .); P=$C/pkg_$T; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_w3b_587_c70/params $P/
  $PY tools/act_mod.py $J $P/model_jit.pt noise $v > /dev/null; A="$A $T=$P/model_jit.pt"
done
$PY tools/s0_eval.py speed/s1x ref=$C/pkg_s1x_ref/model_jit.pt $A > speed/n0.txt 2>&1
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/s1x ref n006 n012 n018 n0236 >> speed/n0.txt 2>&1
echo N0_DONE >> speed/n0.txt
R=$C/pkg_robust3; B=""
for v in "r1 scale 0.90" "r2 scale 0.85" "r3 legscale 0.90"; do
  set -- $v; P=$C/pkg_r3m_$1; mkdir -p $P; rm -rf $P/params; cp -r $R/params $P/
  $PY tools/act_mod.py $R/model_1000_jit.pt $P/model_jit.pt $2 $3 > /dev/null; B="$B $1=$P/model_jit.pt"
done
$PY tools/s0_eval.py speed/r3mod r0=$R/model_1000_jit.pt $B > speed/r3mod.txt 2>&1
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/r3mod r0 r1 r2 r3 >> speed/r3mod.txt 2>&1
echo R3_DONE >> speed/r3mod.txt
