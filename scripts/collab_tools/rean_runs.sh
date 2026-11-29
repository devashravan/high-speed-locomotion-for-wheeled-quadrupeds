#!/usr/bin/env bash
# Objective C reanalysis (27 Nov, the team lead "reanalyse", no training):
#  1. what probe c1p1_1185 (trained on c0 + cFL bars only) does on all 9 PS COMs x uneven / bars, delays, flat peak
#     (c1_screen.sh, label p1185)
#  2. other policies with the corner load: teammate B 8800 (cap-4 package) cFL bars at 1 / 2 / 3 m/s + standing;
#     teammate A's Robust3 if a package is on Mars: cFL / c0 bars at max + standing
#  3. re-centring: COM-vs-footprint offset standing / running for 1076, 1185, teammate B (corner_tq.py) and the
#     kinematic room for a 7 cm footprint shift (recentre_check.py)
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=$H/speed/rean.txt; : > $OUT
P1185=$C/pkg_2026-11-27_14-20-03_c1p1_1185_c70/model_jit.pt
bash tools/c1_screen.sh p1185 $P1185 18 >> $OUT 2>&1
$PY tools/c1_sum.py b1d_1076 p1185 >> $OUT 2>&1
run() {
  local o="$1" n="$2" j="$3"; shift 3
  [ -f "$o/$n/metrics.json" ] && [ -f "$o/$n/timeseries.npz" ] && return
  rm -rf "$o/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$j" --name c --out "$o/$n" --heading-hold line \
      --leg-curve measured --no-plot "$@" > "$o/$n.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge 18 ]; do wait -n; done
}
B="--terrain bars --terrain-height 0.10 --obs-noise 1"
CFL="--payload-kg 10 --com-shift 0.07 0.07 0.14"; C0="--payload-kg 10 --com-shift 0 0 0.14"
echo "packages: $(ls $C | grep -i 'arpit\|rith\|robust' | tr '\n' ' ')" >> $OUT
A=$C/pkg_arpit_c4/model_jit.pt
if [ -f $A ]; then
  O=$H/speed/corner_arpit; mkdir -p $O
  for c in 1.0 2.0 3.0; do for s in 0 1 2; do
    run $O "V__c${c}__cFL__bars__s$s" $A --seed $s --noise-seed $s $B --cmd-vel $c 0 0 --distance 40 --duration 80 $CFL
    run $O "W__c${c}__c0__bars__s$s" $A --seed $s --noise-seed $s $B --cmd-vel $c 0 0 --distance 40 --duration 80 $C0
  done; done
  for p in none c0 cFL; do
    case $p in none) X="";; c0) X="$C0";; cFL) X="$CFL";; esac
    run $O "S__${p}__stand" $A --seed 0 --cmd-vel 0 0 0 --duration 8 $X
  done
fi
R=$(ls -d $C/pkg_*robust3* $C/pkg_rith* 2>/dev/null | head -1)
if [ -n "$R" ] && [ -f $R/model_jit.pt ]; then
  O=$H/speed/corner_robust3; mkdir -p $O
  for s in 0 1 2; do
    run $O "P__cFL__bars__s$s" $R/model_jit.pt --seed $s --noise-seed $s $B --cmd-vel max 0 0 --distance 100 $CFL
    run $O "P__c0__bars__s$s" $R/model_jit.pt --seed $s --noise-seed $s $B --cmd-vel max 0 0 --distance 100 $C0
  done
  run $O "S__cFL__stand" $R/model_jit.pt --seed 0 --cmd-vel 0 0 0 --duration 8 $CFL
fi
wait
cd $H/rith
{
  echo "################ standing, 1076 / 1185 (COM-footprint offset)"
  $PY $H/tools/corner_tq.py $C/pkg_b1d_1076_c70/model_jit.pt "$H/speed/corner_b1d_1076/S__*" 2>&1 | grep -v "^\[" | grep "stand\|STEADY"
  $PY $H/tools/corner_tq.py $P1185 "$H/speed/corner_c1p1_1185/S__*" "$H/speed/c1p_2026-11-27_14-20-03_c1p1_1185/P__c*__bars__s0" 2>&1 | grep -v "^\[" | grep " at \|STEADY"
  if [ -f $A ]; then
    echo "################ teammate B 8800 (cap-4 package)"
    $PY $H/tools/corner_tq.py $A "$H/speed/corner_arpit/S__*" "$H/speed/corner_arpit/V__*" "$H/speed/corner_arpit/W__*" 2>&1 | grep -v "^\[" | grep " at \|STEADY\|LAST\|plateau\|tau_lim"
  fi
  if [ -n "$R" ] && [ -d $H/speed/corner_robust3 ]; then
    echo "################ Robust3 ($R)"
    $PY $H/tools/corner_tq.py $R/model_jit.pt "$H/speed/corner_robust3/*__*" 2>&1 | grep -v "^\[" | grep " at \|STEADY\|LAST"
  fi
  echo "################ re-centring kinematics"
  $PY $H/tools/recentre_check.py $H/speed/corner_b1d_1076/S__none__stand 2>&1
} >> $OUT 2>&1
echo REAN_DONE >> $OUT
