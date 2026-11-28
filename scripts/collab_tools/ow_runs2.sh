#!/usr/bin/env bash
# Wheel-offset wrapper test, batch 2 (dose-response + controls + variants). Adds to speed/ow/ (existing runs kept).
#  p1185: X7 gains 0.25 / 0.5 / 0.75 on x+7, c0, none, cFL (x+7 at 0.5: seeds 0-8); XY7 0.5 on cFL;
#         FX7 (front legs only) 0.5 / 1.0 on x+7, cFL, c0; RX7 (rear legs only) 0.5 / 1.0 on x+7
#  b1076: base c0 / none; X7 0.25 / 0.5 / 0.75 on x+7, cFL, c0, none; FX7 0.5 on x+7, cFL
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
O=$H/speed/ow; mkdir -p $O; OUT=$H/speed/ow2.txt; : > $OUT
JOBS=${1:-40}
declare -A BASE=( [p1185]=$C/pkg_2026-11-27_14-20-03_c1p1_1185_c70 [b1076]=$C/pkg_b1d_1076_c70 )
mk() {
  local L=${1}_${2}g${3}; local P=$C/ow_$L
  mkdir -p $P; rm -rf $P/params; cp -r ${BASE[$1]}/params $P/
  $PY -W ignore tools/offset_wrap.py ${BASE[$1]}/model_jit.pt $P/model_jit.pt $2 $3 >> $OUT 2>&1 || { echo "WRAP_FAIL $L" >> $OUT; exit 1; }
}
run() {
  local L="$1" J="$2" n="$3"; shift 3
  mkdir -p $O/$L
  [ -f "$O/$L/$n/metrics.json" ] && [ -f "$O/$L/$n/timeseries.npz" ] && return
  rm -rf "$O/$L/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$J" --name c --out "$O/$L/$n" --heading-hold line \
      --leg-curve measured --no-plot "$@" > "$O/$L/$n.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
}
pay() { case $1 in none) echo "";; c0) echo "--payload-kg 10 --com-shift 0 0 0.14";; x+7) echo "--payload-kg 10 --com-shift 0.07 0 0.14";;
        cFL) echo "--payload-kg 10 --com-shift 0.07 0.07 0.14";; esac; }
SEEDS="0 1 2"
bars() {
  local L=$1 J=$2; shift 2
  for p in "$@"; do for s in $SEEDS; do
    local part=P; [ $p = none ] && part=N
    run $L $J "${part}__${p}__bars__s$s" --seed $s --noise-seed $s --obs-noise 1 --cmd-vel max 0 0 --distance 100 \
      --terrain bars --terrain-height 0.10 $(pay $p)
  done; done
}
w() { echo $C/ow_${1}/model_jit.pt; }
for g in 0.25 0.5 0.75; do mk p1185 X7 $g; mk b1076 X7 $g; done
mk p1185 XY7 0.5; mk p1185 FX7 0.5; mk p1185 FX7 1.0; mk p1185 RX7 0.5; mk p1185 RX7 1.0; mk b1076 FX7 0.5
for g in 0.25 0.5 0.75; do bars p1185_X7g$g $(w p1185_X7g$g) x+7 c0 none cFL; done
SEEDS="3 4 5 6 7 8"; bars p1185_X7g0.5 $(w p1185_X7g0.5) x+7; bars p1185_base ${BASE[p1185]}/model_jit.pt x+7; SEEDS="0 1 2"
bars p1185_XY7g0.5 $(w p1185_XY7g0.5) cFL
for g in 0.5 1.0; do bars p1185_FX7g$g $(w p1185_FX7g$g) x+7 cFL c0; bars p1185_RX7g$g $(w p1185_RX7g$g) x+7; done
bars b1076_base ${BASE[b1076]}/model_jit.pt c0 none
for g in 0.25 0.5 0.75; do bars b1076_X7g$g $(w b1076_X7g$g) x+7 cFL c0 none; done
bars b1076_FX7g0.5 $(w b1076_FX7g0.5) x+7 cFL
wait
echo "runs with outputs: $(ls -d $O/*/*__*/ 2>/dev/null | wc -l)" >> $OUT
$PY -W ignore tools/ow_sum.py $O >> $OUT 2>&1
echo OW2_DONE >> $OUT
