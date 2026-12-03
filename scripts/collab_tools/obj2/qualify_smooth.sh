#!/usr/bin/env bash
# Training machine, objective 2 stage 7: qualification of the smoothing rule (calves 0.6 / thighs 0.7 rad per step on
# m18v 4724) against m18v. Full team battery (groups A-H, 114 cases x 3 course seeds) on noise seeds 0 1 2, then the
# obstacle group E on noise seeds 3-8; measured leg curve, flipped braking, sensor noise 1.
# Out: ~/claude_stab/smooth_opt/qual_smooth.txt (+ summary csv per label and seed; run folders deleted).
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/smooth_opt; cd $H
export XT_LEG_BRAKE=mirror
OUT=$O/qual_smooth.txt; : > $OUT
run() {  # label pkg noise_seed groups tagprefix
  [ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 705 ] || { echo "QUAL_FAIL disk low" >> $OUT; exit 1; }
  T=$5_$1_n$3; D=speed/deva_sweep/${T}_measured; rm -rf $D
  XARGS="--obs-noise 1 --noise-seed $3 --no-timeseries" LAW=measured bash tools/deva_sweep.sh $T $H/ckpt/$2/model_jit.pt 18 $4
  echo "== $T" >> $OUT
  $PY tools/sweep93.py speed/deva_sweep ${T}_measured >> $OUT 2>&1
  grep -i "FAIL" $D/summary.csv | cut -d, -f1-5 | sed "s/^/      /" >> $OUT
  cp $D/summary.csv $O/summary_${T}.csv
  rm -rf $D speed/deva_sweep_${T}_measured.log
}
for ns in 0 1 2; do for V in m18v=pkg_q_m18v sm=pkg_q_sm0607; do run ${V%%=*} ${V#*=} $ns A,B,C,D,E,F,G,H qb; done; done
echo "QUAL_BATTERY_DONE $(date +%H:%M)" >> $OUT
for ns in 3 4 5 6 7 8; do for V in m18v=pkg_q_m18v sm=pkg_q_sm0607; do run ${V%%=*} ${V#*=} $ns E qo; done; done
echo "QUAL_OBS_DONE $(date +%H:%M)" >> $OUT
