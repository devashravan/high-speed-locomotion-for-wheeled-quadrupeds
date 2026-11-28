#!/usr/bin/env bash
# Objective A step 1g (27 Nov, no training): grid on frozen YS3-620 cap 7, raw wheels.
#   rear thigh offset dth in {0, +0.05, +0.10} x rear calf offset dc in {-0.05, -0.08, -0.12}
#   x swing brake in {n = none, a = 0.05,0.15,0.30,0.02,20, b = 0.05,0.15,0.30,0.02,40}   -> 27 variants t<i>c<j><brake>
# Evals: 100 m dash (6 seeds: peak, held, dip); stop_eval dash + 3 pushes, derating off / STRONG (0.05 rad, kp x0.1).
# -> speed/y4_step1g.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1g.txt; T=y4g
B=$C/pkg_ys3_c70
: > $OUT
G=""
for ti in 0 5 10; do for ci in 5 8 12; do for b in n a b; do
  L=t${ti}c${ci}$b
  case $b in n) S=0 ;; a) S=0.05,0.15,0.30,0.02,20 ;; b) S=0.05,0.15,0.30,0.02,40 ;; esac
  P=$C/pkg_y4_$L; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured none 0 0 $S 0.$(printf %02d $ti),-0.$(printf %02d $ci) > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $L" >> $OUT; exit 1; }
  G="$G $L"
done; done; done
A=""; for v in $G; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash (6 seeds). Reference: raw 5.99 held / 6.08 peak / dip 5.7; label t<dth x100>c<-dc x100><brake n/a/b>" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A 2>/dev/null | cut -c1-58,118-160 >> $OUT
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x 0.1)" >> $OUT
XT_CASES=dash0,push3 XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}' >> $OUT
echo "Y4_STEP1G_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
