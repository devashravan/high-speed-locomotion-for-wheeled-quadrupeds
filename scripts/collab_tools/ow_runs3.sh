#!/usr/bin/env bash
# Wheel-offset wrapper test, batch 4 (Codex 135): speed-matched controls on x+7 bars, probe 1185, seeds 0-5.
#  (a) UNWRAPPED at commands 3.75 / 4.25 / 4.75 / 5.5 (to reach the wrapped policy's ~3.15 m/s at the first bar);
#  (b) FX7 g0.5 with a 6 m run-up (to reach the unwrapped ~3.5 m/s at the first bar, bars start at 7 m).
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
O=$H/speed/ow; OUT=$H/speed/ow3.txt; : > $OUT
J=$C/pkg_2026-11-27_14-20-03_c1p1_1185_c70/model_jit.pt
run() {
  local L="$1" Jp="$2" n="$3"; shift 3
  mkdir -p $O/$L
  [ -f "$O/$L/$n/metrics.json" ] && [ -f "$O/$L/$n/timeseries.npz" ] && return
  rm -rf "$O/$L/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$Jp" --name c --out "$O/$L/$n" --heading-hold line \
      --leg-curve measured --no-plot "$@" > "$O/$L/$n.log" 2>&1 ) &
}
X="--payload-kg 10 --com-shift 0.07 0 0.14 --terrain bars --terrain-height 0.10 --obs-noise 1 --distance 100"
for c in 3.75 4.25 4.75 5.5; do for s in 0 1 2 3 4 5; do
  run p1185_base_cmd$c $J "P__x+7__bars__s$s" --seed $s --noise-seed $s --cmd-vel $c 0 0 --duration 90 $X
done; done
for s in 0 1 2 3 4 5; do
  run p1185_FX7g0.5_ru6 $C/ow_p1185_FX7g0.5/model_jit.pt "P__x+7__bars__s$s" --seed $s --noise-seed $s --cmd-vel max 0 0 --runup 6 $X
  run p1185_base_ru6 $J "P__x+7__bars__s$s" --seed $s --noise-seed $s --cmd-vel max 0 0 --runup 6 $X
done
wait
$PY -W ignore tools/ow_sum.py $O 2>&1 | grep "label\|base_cmd\|_ru6\|p1185_FX7g0.5 *P__x+7\|p1185_base  *P__x+7" >> $OUT
echo OW3_DONE >> $OUT
