#!/usr/bin/env bash
# Objective A step 1k (27 Nov, no training): front-leg shifts on top of the gated s15 base, looking for more HELD speed
# with derating safety. Frozen YS3-620 cap 7, raw wheels, rear thigh +0.03 / rear calf -0.08, whole wrapper gated on the
# forward command (5.0 -> 6.0), brake 0.05,0.15,0.30,0.02,B.
#   f<fth>c<fc>b<B>: front thigh +0.03 / +0.05 / +0.08  x  front calf 0 / -0.05  x  B 15 / 25
# Evals: dash (6 seeds); stop_eval dash + pushes, derating off / STRONG (0.05 rad, kp x0.1). -> speed/y4_step1k.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1k.txt; T=y4k
B=$C/pkg_ys3_c70
: > $OUT
G=""
for ft in 3 5 8; do for fc in 0 5; do for b in 15 25; do
  L=f${ft}c${fc}b$b
  P=$C/pkg_y4_$L; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured none 0 0 0.05,0.15,0.30,0.02,$b \
    0.03,-0.08,0.0$ft,-0.0$fc 5.0,6.0,all > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $L" >> $OUT; exit 1; }
  G="$G $L"
done; done; done
A=""; for v in $G; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash cap 7 (6 seeds). Reference: raw 5.99 held / 6.08 peak; s15 6.03 / 6.16" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A 2>/dev/null >> $OUT
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x 0.1)" >> $OUT
XT_CASES=dash0,push3 XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}' >> $OUT
echo "Y4_STEP1K_DONE $(date +%H:%M)" >> $OUT
