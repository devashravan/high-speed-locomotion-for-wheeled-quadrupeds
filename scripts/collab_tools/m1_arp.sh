#!/usr/bin/env bash
# Planning fact 3 (Mars, no training): posture of teammate B 8800 (cap-4 package), which crosses loaded bars, vs b1d_1076
# and the student at the SAME command 4.0 m/s: flat unloaded, bars unloaded, bars 10 kg c0 / x+7, flat 10 kg x+7.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
O=$H/speed/m1arp; OUT=$H/speed/m1_arp.txt; : > $OUT
declare -A POL=( [arpit_c4]=$C/pkg_arpit_c4/model_jit.pt [b1d_1076]=$C/pkg_b1d_1076_c70/model_jit.pt [c2a_1200]=$C/pkg_2026-11-27_18-04-07_c2a_1200_c70/model_jit.pt )
run() {
  local L="$1" n="$2"; shift 2
  mkdir -p $O/$L
  [ -f "$O/$L/$n/metrics.json" ] && [ -f "$O/$L/$n/timeseries.npz" ] && return
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy ${POL[$L]} --name c --out "$O/$L/$n" --heading-hold line \
      --leg-curve measured --no-plot --obs-noise 1 --cmd-vel 4.0 0 0 --distance 100 --duration 60 "$@" > /dev/null 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge 16 ]; do wait -n; done
}
BARS="--terrain bars --terrain-height 0.10"; C0="--payload-kg 10 --com-shift 0 0 0.14"; XF="--payload-kg 10 --com-shift 0.07 0 0.14"
for L in arpit_c4 b1d_1076 c2a_1200; do for s in 0 1 2; do
  run $L "F__none__flat4__s$s" --seed $s --noise-seed $s
  run $L "N__none__bars4__s$s" --seed $s --noise-seed $s $BARS
  run $L "P__c0__bars4__s$s" --seed $s --noise-seed $s $BARS $C0
  run $L "P__x+7__bars4__s$s" --seed $s --noise-seed $s $BARS $XF
  run $L "F__x+7__flat4__s$s" --seed $s --noise-seed $s $XF
done; done
wait
$PY -W ignore tools/ow_sum.py $O 2>&1 | cut -c1-62 >> $OUT
$PY -W ignore tools/posture_audit.py $O >> $OUT 2>&1
echo M1ARP_DONE >> $OUT
