#!/usr/bin/env bash
# Corner analysis extra runs (no training): for b1d_1076 and probe c1p1_1185 -
#   V  bars 10 cm, 10 kg cFL, commands 1 / 2 / 3 m/s, s0-2, 40 m (time cap 60 s)
#   S  standing still 8 s on flat (cmd 0): none / c0 / cFL
# Then corner_tq.py on these + the probe screen dirs (P c0 / cFL / N none, bars, full command).
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
declare -A POL=( [b1d_1076]=$H/ckpt/pkg_b1d_1076_c70/model_jit.pt [c1p1_1185]=$H/ckpt/pkg_2026-11-27_14-20-03_c1p1_1185_c70/model_jit.pt )
run() {
  local o="$1" n="$2" j="$3"; shift 3
  [ -f "$o/$n/metrics.json" ] && [ -f "$o/$n/timeseries.npz" ] && return
  rm -rf "$o/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$j" --name c --out "$o/$n" --heading-hold line \
      --leg-curve measured --no-plot "$@" > "$o/$n.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge 18 ]; do wait -n; done
}
for L in b1d_1076 c1p1_1185; do
  J=${POL[$L]}; [ -f $J ] || { echo "missing $J"; exit 1; }
  O=$H/speed/corner_$L; mkdir -p $O
  for c in 1.0 2.0 3.0; do for s in 0 1 2; do
    run $O "V__c${c}__cFL__bars__s$s" $J --seed $s --noise-seed $s --obs-noise 1 --cmd-vel $c 0 0 --distance 40 --duration 60 \
      --terrain bars --terrain-height 0.10 --payload-kg 10 --com-shift 0.07 0.07 0.14
  done; done
  run $O "S__none__stand" $J --seed 0 --cmd-vel 0 0 0 --duration 8
  run $O "S__c0__stand" $J --seed 0 --cmd-vel 0 0 0 --duration 8 --payload-kg 10 --com-shift 0 0 0.14
  run $O "S__cFL__stand" $J --seed 0 --cmd-vel 0 0 0 --duration 8 --payload-kg 10 --com-shift 0.07 0.07 0.14
done
wait
P1=$H/speed/c1p_2026-11-27_14-20-03_c1p1_1185; P0=$H/speed/c1p_b1d_1076
cd $H/rith
for L in b1d_1076 c1p1_1185; do
  [ $L = b1d_1076 ] && PD=$P0 || PD=$P1
  echo "################ $L"
  $PY $H/tools/corner_tq.py ${POL[$L]} "$H/speed/corner_$L/S__*" "$PD/P__cFL__bars__s[0-5]" "$PD/P__c0__bars__s[0-2]" \
      "$PD/N__none__bars__s0" "$H/speed/corner_$L/V__*" 2>&1 | grep -v "^\["
done > $H/speed/corner_tq.txt
echo CORNER_DONE >> $H/speed/corner_tq.txt
