#!/usr/bin/env bash
# ChatGPT Round 99 steps 1-2 (26 Nov), CPU only:
#  (a) Robust3 jit weight check (state_dict names / shapes)
#  (b) r2 (x0.85) fixed-command sweep 5.5 ... 7.5, 2 noise seeds (a21_eval XT_A21_FIX): held vx, flight, landing force,
#      stance, gaps, drift
#  (c) selective scaling R3a-e (hip / thigh+calf / wheel) at commands 7.0 and 7.5, same metrics
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
$PY tools/r3_jit_check.py > speed/r3_jit.txt 2>&1
for v in "a 0.85 0.80 0.85" "b 0.85 0.90 0.85" "c 0.85 0.80 1.00" "d 0.85 0.85 1.00" "e 1.00 0.85 0.85"; do
  set -- $v; P=$C/pkg_r3s_$1; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_robust3/params $P/
  $PY tools/act_scale3.py $C/pkg_robust3/model_1000_jit.pt $P/model_jit.pt $2 $3 $4 > /dev/null
done
XT_A21_FIX=5.5,6.0,6.25,6.5,6.75,7.0,7.25,7.5 $PY tools/a21_eval.py speed/r3_sweep r2=$C/pkg_r3m_r2/model_jit.pt \
  > speed/r3_sweep.txt 2>&1
XT_A21_FIX=7.0,7.5 $PY tools/a21_eval.py speed/r3_scale ra=$C/pkg_r3s_a/model_jit.pt rb=$C/pkg_r3s_b/model_jit.pt \
  rc=$C/pkg_r3s_c/model_jit.pt rd=$C/pkg_r3s_d/model_jit.pt re=$C/pkg_r3s_e/model_jit.pt > speed/r3_scale.txt 2>&1
echo R3AUDIT_DONE >> speed/r3_scale.txt
