#!/usr/bin/env bash
# S1-X stride-amplitude sweep (26 Nov, ChatGPT Round 95): YS3-620 at cap 7.0, wheel targets governed at 40 rad/s,
# alpha front / rear: X0 0/0, X1 .05/.05, X2 .10/.10, X3 .15/.15, X4 0/.10, X5 .10/0; plus the ungoverned reference.
# 100 m dash, measured law, 6 noisy seeds (s0_eval.py) -> speed/s1x.txt ; then the gait audit -> speed/s1x_audit.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
J=$C/pkg_ys3_620_c60/model_620_jit.pt
mk() { P=$C/pkg_s1x_$1; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_w3b_587_c70/params $P/; echo $P; }
P=$(mk ref); cp $J $P/model_jit.pt
A="ref=$P/model_jit.pt"
for v in "x0 0 0" "x1 0.05 0.05" "x2 0.10 0.10" "x3 0.15 0.15" "x4 0 0.10" "x5 0.10 0"; do
  set -- $v
  P=$(mk $1); $PY tools/stride_teacher.py $J $P/model_jit.pt $2 $3 40 > /dev/null
  A="$A $1=$P/model_jit.pt"
done
$PY tools/s0_eval.py speed/s1x $A > speed/s1x.txt 2>&1
echo S1X_DONE >> speed/s1x.txt
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/s1x ref x0 x1 x2 x3 x4 x5 > speed/s1x_audit.txt 2>&1
echo AUDIT_DONE >> speed/s1x_audit.txt
