#!/usr/bin/env bash
# S1-P round 2 (26 Nov): the 10-30 mm pushes fired (window open 22-33 % of cruise) but changed nothing: at kp 40 a
# 0.086 rad offset is only ~3.4 N.m of thigh torque. Torque-sized pushes: 60 / 100 / 150 mm (0.17-0.43 rad, ~7-17 N.m),
# joint cap 0.45 rad; all legs and rear-only. YS3-620, cap 7, governor 40, 6 seeds + audit.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
J=$C/pkg_ys3_620_c60/model_620_jit.pt
A=""
for v in "p7 60 0 1111" "p8 100 0 1111" "p9 150 0 1111" "p10 100 0 0011" "p11 100 0 1100"; do
  set -- $v
  P=$C/pkg_s1p_$1; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_w3b_587_c70/params $P/
  $PY tools/push_teacher.py $J $P/model_jit.pt $2 $3 $4 40 0.45 > /dev/null
  A="$A $1=$P/model_jit.pt"
done
A="$A x0=$C/pkg_s1x_x0/model_jit.pt"
$PY tools/s0_eval.py speed/s1x $A > speed/s1p2.txt 2>&1
echo S1P_DONE >> speed/s1p2.txt
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/s1x x0 p7 p8 p9 p10 p11 > speed/s1p2_audit.txt 2>&1
echo AUDIT_DONE >> speed/s1p2_audit.txt
