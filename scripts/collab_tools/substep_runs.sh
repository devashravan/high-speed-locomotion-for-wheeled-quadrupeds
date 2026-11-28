#!/usr/bin/env bash
# Substep check: replay the corner-fall cases through substep_eval.py (evaluator unchanged, every substep logged).
#   1076: P cFL bars s0-5;  probe 1185: P cFL bars s0-5 + P c0 bars s0-2 (clean reference)
# Same args as c1p_screen.sh, so the trajectories should match the earlier runs (checked in substep_ana.py).
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
declare -A POL=( [b1d_1076]=$H/ckpt/pkg_b1d_1076_c70/model_jit.pt [c1p1_1185]=$H/ckpt/pkg_2026-11-27_14-20-03_c1p1_1185_c70/model_jit.pt )
run() {
  local o="$1" n="$2" j="$3"; shift 3
  [ -f "$o/$n/substep.npz" ] && [ -f "$o/$n/timeseries.npz" ] && return
  rm -rf "$o/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY $H/tools/substep_eval.py --policy "$j" --name c --out "$o/$n" --distance 100 --heading-hold line \
      --leg-curve measured --no-plot "$@" > "$o/$n.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge 15 ]; do wait -n; done
}
B="--terrain bars --terrain-height 0.10 --obs-noise 1 --cmd-vel max 0 0"
for L in b1d_1076 c1p1_1185; do
  O=$H/speed/substep_$L; mkdir -p $O
  for s in 0 1 2 3 4 5; do run $O "P__cFL__bars__s$s" ${POL[$L]} --seed $s --noise-seed $s $B --payload-kg 10 --com-shift 0.07 0.07 0.14; done
done
for s in 0 1 2; do run $H/speed/substep_c1p1_1185 "P__c0__bars__s$s" ${POL[c1p1_1185]} --seed $s --noise-seed $s $B --payload-kg 10 --com-shift 0 0 0.14; done
wait
cd $H
$PY tools/substep_ana.py speed/substep_b1d_1076 speed/c1p_b1d_1076 speed/substep_c1p1_1185 speed/c1p_2026-11-27_14-20-03_c1p1_1185 \
  > speed/substep_ana.txt 2>&1
echo SUBSTEP_DONE >> speed/substep_ana.txt
