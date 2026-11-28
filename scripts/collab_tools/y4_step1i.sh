#!/usr/bin/env bash
# Objective A step 1i (27 Nov, no training): sprint-gated wrapper + lighter brakes, with the obstacle group.
# All: frozen YS3-620 cap 7, raw wheels, rear thigh +0.03 / rear calf -0.08, whole wrapper (offsets AND brake) gated on
# the forward command: off below 5.0 m/s, full above 6.0 m/s.
#   s15 brake 0.05,0.15,0.30,0.02,15   s10 ... ,10   s05 ... ,5   n15 0.03,0.10,0.20,0.02,15   s00 no brake (offsets only)
#   raw = YS3-620 cap 7 unmodified
# Evals: dash (6 seeds); tracking sweep (s15 only); stop_eval dash / pushes / uneven 8 cm / mixed course with derating
# off and STRONG (0.05 rad, kp x0.1); battery group E (obstacles) x 3 noise seeds with the self-contact check.
# -> speed/y4_step1i.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; S=$PWD/speed; OUT=speed/y4_step1i.txt; T=y4i
B=$C/pkg_ys3_c70
: > $OUT
mk() {  # mk <label> <guard spec>
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured none 0 0 $2 0.03,-0.08 5.0,6.0,all > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $1" >> $OUT; exit 1; }
}
mk s15 0.05,0.15,0.30,0.02,15
mk s10 0.05,0.15,0.30,0.02,10
mk s05 0.05,0.15,0.30,0.02,5
mk n15 0.03,0.10,0.20,0.02,15
mk s00 0
G="s15 s10 s05 n15 s00"
A="raw=$B/model_jit.pt"; for v in $G; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash (6 seeds)" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A 2>/dev/null >> $OUT
echo "=== $(date +%H:%M) tracking, s15 (YS3: 2.51 / 3.48 / 4.47 / 4.98 / 5.81 at 2.5 / 3.5 / 4.5 / 5.0 / 6.0)" >> $OUT
rm -rf $S/s0_sweep/y4i_s15*
$PY tools/speed_sweep.py $S/s0_sweep y4i_s15=$C/pkg_y4_s15/model_jit.pt 2>/dev/null | cut -c1-30 >> $OUT
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x 0.1)" >> $OUT
XT_CASES=dash0,push3,uneven8,mixed XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}' >> $OUT
echo "=== $(date +%H:%M) battery group E (obstacles), noise seeds 0-2, with self-contact pairs" >> $OUT
one() {  # one <label> <jit>
  for ns in 0 1 2; do
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh y4i_$1_n$ns $2 10 E
  done
}
one raw $B/model_jit.pt & one s15 $C/pkg_y4_s15/model_jit.pt & wait
one s10 $C/pkg_y4_s10/model_jit.pt & one s05 $C/pkg_y4_s05/model_jit.pt & wait
one n15 $C/pkg_y4_n15/model_jit.pt & one s00 $C/pkg_y4_s00/model_jit.pt & wait
for v in raw $G; do for ns in 0 1 2; do
  $PY tools/sweep93.py speed/deva_sweep y4i_${v}_n${ns}_measured 2>&1 | head -2 >> $OUT
  $PY tools/selfcol_pairs.py speed/deva_sweep/y4i_${v}_n${ns}_measured 2>&1 | tail -1 >> $OUT
done; done
echo "Y4_STEP1I_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
