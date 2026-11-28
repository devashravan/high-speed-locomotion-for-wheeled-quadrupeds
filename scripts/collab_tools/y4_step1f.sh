#!/usr/bin/env bash
# Objective A step 1f (27 Nov, no training), frozen YS3-620 cap 7, raw wheels:
#   lighter / later swing brakes around rb1 (m0,m1,m2,Tp,B):
#     c1 0.05,0.10,0.16,0.02,40  c2 0.05,0.15,0.20,0.02,40  c3 0.05,0.15,0.30,0.02,20
#     c4 0.05,0.15,0.30,0.02,30  c5 0.03,0.12,0.18,0.02,60  c6 0.05,0.15,0.30,0.01,40
#   rear-leg operating-point offsets (rear thigh, rear calf target, rad), no guard:
#     o1 0,-0.08   o2 -0.05,-0.08   o3 +0.05,-0.08   o4 0,-0.15     o5 = rb1 guard + 0,-0.08
# Evals: 100 m dash (6 seeds); stop_eval dash + 3 pushes, derating off / STRONG (0.05 rad, kp x0.1). -> speed/y4_step1f.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1f.txt; T=y4f
B=$C/pkg_ys3_c70
: > $OUT
mk() {  # mk <label> <guard spec> <rear offsets>
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured none 0 0 $2 $3 > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $1" >> $OUT; exit 1; }
}
mk c1 0.05,0.10,0.16,0.02,40 0
mk c2 0.05,0.15,0.20,0.02,40 0
mk c3 0.05,0.15,0.30,0.02,20 0
mk c4 0.05,0.15,0.30,0.02,30 0
mk c5 0.03,0.12,0.18,0.02,60 0
mk c6 0.05,0.15,0.30,0.01,40 0
mk o1 0 0,-0.08
mk o2 0 -0.05,-0.08
mk o3 0 0.05,-0.08
mk o4 0 0,-0.15
mk o5 0.05,0.15,0.30,0.02,40 0,-0.08
G="c1 c2 c3 c4 c5 c6 o1 o2 o3 o4 o5"
A=""; for v in $G; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash (6 seeds). Reference: raw 5.99 held / 6.08 peak; rb1 5.61 / 5.81" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A 2>/dev/null >> $OUT
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x 0.1)" >> $OUT
XT_CASES=dash0,push3 XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}' >> $OUT
echo "Y4_STEP1F_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
