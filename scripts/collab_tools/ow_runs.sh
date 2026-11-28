#!/usr/bin/env bash
# Objective C replan step 1 (no training): wheel-offset wrapper test on the active machine.
# Policies: probe c1p1_1185 and b1d_1076. Wrappers (tools/offset_wrap.py): X7 at gain 0.5 / 1.0 / 1.5 (footprint
# forward 3.5 / 7 / 10.5 cm), XY7 (forward + left 7 cm). Cases: standing 8 s on flat and bars 10 cm at full command
# (obs noise, 0 ms, 100 m), 10 kg at x+7 (front-centre), cFL, c0, and unloaded.  Out: speed/ow/<label>/, speed/ow.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
O=$H/speed/ow; mkdir -p $O; OUT=$H/speed/ow.txt; : > $OUT
JOBS=${1:-40}
declare -A BASE=( [p1185]=$C/pkg_2026-11-27_14-20-03_c1p1_1185_c70 [b1076]=$C/pkg_b1d_1076_c70 )
mk() {  # <policy key> <preset> <gain> -> package ckpt/ow_<key>_<preset><gain>
  local L=${1}_${2}g${3}; local P=$C/ow_$L
  mkdir -p $P; rm -rf $P/params; cp -r ${BASE[$1]}/params $P/
  $PY tools/offset_wrap.py ${BASE[$1]}/model_jit.pt $P/model_jit.pt $2 $3 >> $OUT 2>&1 || { echo "WRAP_FAIL $L" >> $OUT; exit 1; }
}
run() {  # <label> <policy jit> <case name> <args...>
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
bars() {  # <label> <jit> <payload keys...>
  local L=$1 J=$2; shift 2
  for p in "$@"; do for s in 0 1 2; do
    local part=P; [ $p = none ] && part=N
    run $L $J "${part}__${p}__bars__s$s" --seed $s --noise-seed $s --obs-noise 1 --cmd-vel max 0 0 --distance 100 \
      --terrain bars --terrain-height 0.10 $(pay $p)
  done; done
}
stand() { local L=$1 J=$2; shift 2; for p in "$@"; do run $L $J "S__${p}__stand" --seed 0 --cmd-vel 0 0 0 --duration 8 $(pay $p); done; }
mk p1185 X7 0.5; mk p1185 X7 1.0; mk p1185 X7 1.5; mk p1185 XY7 1.0; mk b1076 X7 1.0; mk b1076 XY7 1.0
J=${BASE[p1185]}/model_jit.pt
bars p1185_base $J x+7 c0 none cFL;            stand p1185_base $J x+7 cFL none
bars p1185_X7g0.5 $C/ow_p1185_X7g0.5/model_jit.pt x+7
bars p1185_X7g1.0 $C/ow_p1185_X7g1.0/model_jit.pt x+7 c0 none cFL; stand p1185_X7g1.0 $C/ow_p1185_X7g1.0/model_jit.pt x+7 cFL none
bars p1185_X7g1.5 $C/ow_p1185_X7g1.5/model_jit.pt x+7;             stand p1185_X7g1.5 $C/ow_p1185_X7g1.5/model_jit.pt x+7
bars p1185_XY7g1.0 $C/ow_p1185_XY7g1.0/model_jit.pt cFL;           stand p1185_XY7g1.0 $C/ow_p1185_XY7g1.0/model_jit.pt cFL
J=${BASE[b1076]}/model_jit.pt
bars b1076_base $J x+7 cFL;                    stand b1076_base $J x+7
bars b1076_X7g1.0 $C/ow_b1076_X7g1.0/model_jit.pt x+7 cFL;         stand b1076_X7g1.0 $C/ow_b1076_X7g1.0/model_jit.pt x+7
bars b1076_XY7g1.0 $C/ow_b1076_XY7g1.0/model_jit.pt cFL
wait
echo "runs with outputs: $(ls -d $O/*/*__*/ 2>/dev/null | wc -l)" >> $OUT
grep -l "Traceback" $O/*/*.log 2>/dev/null | head -5 >> $OUT
$PY tools/ow_sum.py $O >> $OUT 2>&1
echo OW_DONE >> $OUT
