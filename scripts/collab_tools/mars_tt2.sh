#!/usr/bin/env bash
# Mars side (30 Nov, NO training): a SECOND bank of 36 noise seeds (36-71) of the 100 m dash at 0 / 30 ms for m3 @2380
# and the four veto teachers of chain108 (packages ckpt/pkg_ps_tl|t05|t10|t15, already built), flipped braking law.
# Why: worst-of-36 wheel distance and the count of delayed self-contacts are single-seed events (tl 278.5 mm on one
# seed, t10 4 of 36 delayed contacts but t15 0); a second bank says whether they are real.   Out: speed/ps_tt2.txt
set -u
export XT_LEG_BRAKE=mirror
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
OUT=$H/speed/ps_tt2.txt; : > $OUT
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 700 ] || { echo "PS_FAIL disk low" >> $OUT; exit 1; }
while pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 15; done
C=$H/ckpt; POL="m3s36=$C/pkg_m3_2380_c70/model_jit.pt"; LAB="m3s36"
for L in ps_tl ps_t05 ps_t10 ps_t15; do
  [ -f $C/pkg_$L/model_jit.pt ] || { echo "PS_FAIL missing $L" >> $OUT; exit 1; }
  POL="$POL $L=$C/pkg_$L/model_jit.pt"; LAB="$LAB $L"
done
for L in $LAB; do rm -rf speed/d1/$L; done
XT_D1_KINDS=F XT_D1_NSEED=36 XT_D1_SEED0=36 XT_JOBS=16 $PY -W ignore tools/d1_meas.py speed/d1 $POL >> $OUT 2>&1
for L in $LAB; do rm -rf speed/d1/$L; done
df -Pm / | awk 'NR==2 {print $4 " MB free"}' >> $OUT
echo "PS_DONE $(date +%H:%M)" >> $OUT
