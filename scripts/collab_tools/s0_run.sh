#!/usr/bin/env bash
# S0-40 wheel governor (W3B-587, cap 7.0: ctl / 42 / 40 / 38) + wheel-lock yaw ablation (W3B-587 wheel actions x 1.0 /
# 0.5 / 0.0 at (0, 0, +-1)). No training. -> speed/s0_40.txt, speed/yaw_lock.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=ckpt
B=$C/pkg_w3b_587_c70
A=""
for v in 42 40 38; do
  P=$C/pkg_s040_g$v; mkdir -p $P; rm -rf $P/params; cp -r $B/params $P/
  $PY tools/wheel_gov.py $B/model_jit.pt $P/model_jit.pt clip $v
  A="$A g$v=$HOME/claude_stab/$P/model_jit.pt"
done
$PY tools/s0_eval.py speed/s0_40 ctl=$HOME/claude_stab/$B/model_jit.pt $A > speed/s0_40.txt 2>&1
echo S0_DONE >> speed/s0_40.txt
Y=""
for v in 0.5 0.0; do
  T=$(echo $v | tr -d .); P=$C/pkg_ylock_$T; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_w3b_587_c60/params $P/
  $PY tools/wheel_gov.py $C/pkg_w3b_587_c60/model_587_jit.pt $P/model_jit.pt scale $v
  Y="$Y w$T=$HOME/claude_stab/$P/model_jit.pt"
done
PYTHONPATH=$HOME/claude_stab $PY tools/yaw_inplace.py speed/yaw_lock w10=$HOME/claude_stab/$C/pkg_w3b_587_c60/model_587_jit.pt $Y > speed/yaw_lock.txt 2>&1
echo YAWLOCK_DONE >> speed/yaw_lock.txt
