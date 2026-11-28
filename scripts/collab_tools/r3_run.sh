#!/usr/bin/env bash
# Robust3 checks (26 Nov): Robust3 alone, and W3B launch -> Robust3 cruise via the evaluator's --handover-policy
# (handover ends 2.0 s / 3.0 s after the command onset). -> speed/r3_check.txt
cd $HOME/claude_stab
R3=$HOME/claude_stab/ckpt/pkg_robust3/model_1000_jit.pt
W=$HOME/claude_stab/ckpt/pkg_w3b_587_c60/model_587_jit.pt
PYTHONPATH=$HOME/claude_stab $HOME/venvs/dhav/bin/python tools/r3_check.py speed/r3_check \
  "robust3|$R3|" \
  "w3b_then_r3_2s|$R3|--handover-policy $W --handover-end-s 2.0 --handover-blend-s 0.5" \
  "w3b_then_r3_3s|$R3|--handover-policy $W --handover-end-s 3.0 --handover-blend-s 0.8" > speed/r3_check.txt 2>&1
echo R3_DONE >> speed/r3_check.txt
