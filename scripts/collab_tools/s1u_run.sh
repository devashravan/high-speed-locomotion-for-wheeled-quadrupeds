#!/usr/bin/env bash
# S1-U early rear unloading (26 Nov): slip audit shows the rear wheels sliding forward (+1.3-1.5 m/s) while down 65-70 %
# of the cruise = braking. Lift the rear wheels in late stance (Jacobian, mode 1): az 20 / 40 / 60 mm over u 0.5-1.0 or
# 0.6-1.1; one variant also front. YS3-620, cap 7, governor 40, 6 seeds + gait audit + slip audit.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
J=$C/pkg_ys3_620_c60/model_620_jit.pt
A=""
for v in "u1 0011 20 0.5 1.0" "u2 0011 40 0.5 1.0" "u3 0011 60 0.5 1.0" "u4 0011 40 0.6 1.1" "u5 1111 40 0.5 1.0" "u6 0011 40 0.4 0.9"; do
  set -- $v
  P=$C/pkg_s1u_$1; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_w3b_587_c70/params $P/
  $PY tools/push_teacher.py $J $P/model_jit.pt 0 1 $2 40 0.45 $3 $4 $5 > /dev/null
  A="$A $1=$P/model_jit.pt"
done
A="$A x0=$C/pkg_s1x_x0/model_jit.pt"
$PY tools/s0_eval.py speed/s1x $A > speed/s1u.txt 2>&1
echo S1U_DONE >> speed/s1u.txt
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/s1x x0 u1 u2 u3 u4 u5 u6 > speed/s1u_audit.txt 2>&1
PYTHONPATH=$PWD $PY tools/slip_audit.py speed/s1x/x0_s0 speed/s1x/u1_s0 speed/s1x/u2_s0 speed/s1x/u3_s0 speed/s1x/u4_s0 speed/s1x/u5_s0 speed/s1x/u6_s0 >> speed/s1u_audit.txt 2>&1
echo AUDIT_DONE >> speed/s1u_audit.txt
