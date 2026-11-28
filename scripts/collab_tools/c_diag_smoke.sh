#!/usr/bin/env bash
# One run of c_diag (R nopay runup 3.0, corner bars) into its out dir (the full run skips it) + the table on it.
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; J=$H/ckpt/pkg_b1d_1076_c70/model_jit.pt
O=$H/speed/cdiag_b1d_1076; mkdir -p $O
for p in "nopay::" "cFL:--payload-kg 10 --com-shift 0.07 0.07 0.14"; do
  n=${p%%:*}; a=${p#*:}; a=${a#:}
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
    scripts/eval_scenario_dhav1w.py --policy $J --name c --out $O/R__${n}__ru3.0__s0 --distance 100 --heading-hold line \
    --leg-curve measured --no-plot --seed 0 --cmd-vel max 0 0 $a --runup 3.0 --terrain bars --terrain-height 0.10 \
    > $O/R__${n}__ru3.0__s0.log 2>&1 ) &
done
wait
$PY $H/tools/c_diag.py $O
