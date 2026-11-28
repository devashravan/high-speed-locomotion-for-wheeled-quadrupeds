#!/usr/bin/env bash
# Objective A step 1h (27 Nov, no training): fine search around the 1g winners on frozen YS3-620 cap 7, raw wheels.
# Label -> gov95 guard spec (m0,m1,m2,Tp,B) and offsets (rear thigh, rear calf[, front thigh, front calf]).
#  A: rear thigh {0.03,0.05,0.07} x rear calf {-0.08,-0.10,-0.12} x brake B {15,25} (0.05,0.15,0.30,0.02,B)
#  F: front-leg shifts on top of (0.05,-0.10, B 20)
#  S: brake shapes on top of (0.05,-0.10)
# Evals: 100 m dash (6 seeds); stop_eval dash + 3 pushes, derating off / STRONG (0.05 rad, kp x0.1). -> speed/y4_step1h.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1h.txt; T=y4h
B=$C/pkg_ys3_c70
: > $OUT
G=""
mk() {  # mk <label> <guard spec> <offsets>
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured none 0 0 $2 $3 > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $1" >> $OUT; exit 1; }
  G="$G $1"; echo "$1 = guard $2 offsets $3" >> $OUT
}
for t in 3 5 7; do for c in 8 10 12; do for b in 15 25; do
  mk A${t}c${c}b$b 0.05,0.15,0.30,0.02,$b 0.0$t,-0.$(printf %02d $c)
done; done; done
mk Fa 0.05,0.15,0.30,0.02,20 0.05,-0.10,0.05,0.00
mk Fb 0.05,0.15,0.30,0.02,20 0.05,-0.10,-0.05,0.00
mk Fc 0.05,0.15,0.30,0.02,20 0.05,-0.10,0.00,-0.05
mk Fd 0.05,0.15,0.30,0.02,20 0.05,-0.10,0.00,0.05
mk Fe 0.05,0.15,0.30,0.02,20 0.05,-0.10,0.05,-0.05
mk S0 0.05,0.15,0.30,0.02,20 0.05,-0.10
mk S1 0.05,0.15,0.30,0.01,30 0.05,-0.10
mk S2 0.05,0.12,0.25,0.02,20 0.05,-0.10
mk S3 0.03,0.10,0.20,0.02,30 0.05,-0.10
mk S4 0.05,0.15,0.20,0.02,20 0.05,-0.10
A=""; for v in $G; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash (6 seeds). Reference: raw 5.99 held / 6.08 peak / dip 5.7" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A 2>/dev/null >> $OUT
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x 0.1)" >> $OUT
XT_CASES=dash0,push3 XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}' >> $OUT
echo "Y4_STEP1H_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
