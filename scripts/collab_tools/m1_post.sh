#!/usr/bin/env bash
# Planning facts 2 (Mars, no training): b1d_1076 on the same 36 held-out cases as the C2 screen (speed/c2/<run>/
# ref_1076), then the posture audit: 1076 vs probe 1185 vs always-on wrapper vs students, and loaded flat (m1pre).
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=$H/speed/m1_post.txt; : > $OUT
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c2a | tail -1); O=$H/speed/c2/$(basename $R)
J=$C/pkg_b1d_1076_c70/model_jit.pt; L=ref_1076; mkdir -p $O/$L
run() {
  local n="$1"; shift
  [ -f "$O/$L/$n/metrics.json" ] && [ -f "$O/$L/$n/timeseries.npz" ] && return
  rm -rf "$O/$L/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$J" --name c --out "$O/$L/$n" --heading-hold line \
      --leg-curve measured --no-plot --obs-noise 1 --cmd-vel max 0 0 --distance 100 "$@" > /dev/null 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge 16 ]; do wait -n; done
}
pay() { case $1 in none) echo "";; c0) echo "--payload-kg 10 --com-shift 0 0 0.14";; x+7) echo "--payload-kg 10 --com-shift 0.07 0 0.14";;
        x-7) echo "--payload-kg 10 --com-shift -0.07 0 0.14";; cFL) echo "--payload-kg 10 --com-shift 0.07 0.07 0.14";; esac; }
for s in 10 11 12 13 14 15 16 17 18; do run "P__x+7__bars__s$s" --seed $s --noise-seed $s --terrain bars --terrain-height 0.10 $(pay x+7); done
for s in 10 11 12 13 14 15; do
  run "P__c0__bars__s$s" --seed $s --noise-seed $s --terrain bars --terrain-height 0.10 $(pay c0)
  run "F__none__flat__s$s" --seed $s --noise-seed $s
done
for s in 10 11 12; do
  run "N__none__bars__s$s" --seed $s --noise-seed $s --terrain bars --terrain-height 0.10
  run "P__cFL__bars__s$s" --seed $s --noise-seed $s --terrain bars --terrain-height 0.10 $(pay cFL)
  run "P__x-7__bars__s$s" --seed $s --noise-seed $s --terrain bars --terrain-height 0.10 $(pay x-7)
  run "U__x+7__uneven__s$s" --seed $s --noise-seed $s --terrain uneven --terrain-height 0.06 $(pay x+7)
  run "F__x+7__flat__s$s" --seed $s --noise-seed $s $(pay x+7)
done
wait
echo "######## held-out screen incl. 1076" >> $OUT
$PY -W ignore tools/ow_sum.py $O 2>&1 | grep "label\|ref_1076\|ref_1185\|c2a_1200" >> $OUT
echo "######## posture: 36 held-out cases" >> $OUT
$PY -W ignore tools/posture_audit.py $O ref_1076 ref_1185 ref_FX7 c2a_1200 c2a_1264 >> $OUT 2>&1
echo "######## posture: flat, 10 kg at the 9 PS COMs (1076 vs student)" >> $OUT
$PY -W ignore tools/posture_audit.py $H/speed/m1pre >> $OUT 2>&1
echo M1POST_DONE >> $OUT
