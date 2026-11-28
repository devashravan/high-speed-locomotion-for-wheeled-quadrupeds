#!/usr/bin/env bash
# S1-P thigh-driven propulsion sweep (26 Nov): YS3-620, cap 7, wheel governor 40. 100 m, 6 noisy seeds + gait audit.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
J=$C/pkg_ys3_620_c60/model_620_jit.pt
A=""
for v in "p1 10 0 1111" "p2 20 0 1111" "p3 30 0 1111" "p4 20 1 1111" "p5 20 0 0011" "p6 20 0 1100"; do
  set -- $v
  P=$C/pkg_s1p_$1; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_w3b_587_c70/params $P/
  $PY tools/push_teacher.py $J $P/model_jit.pt $2 $3 $4 40 > /dev/null
  A="$A $1=$P/model_jit.pt"
done
A="$A x0=$C/pkg_s1x_x0/model_jit.pt"
$PY tools/s0_eval.py speed/s1x $A > speed/s1p.txt 2>&1
echo S1P_DONE >> speed/s1p.txt
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/s1x x0 p1 p2 p3 p4 p5 p6 > speed/s1p_audit.txt 2>&1
echo AUDIT_DONE >> speed/s1p_audit.txt
