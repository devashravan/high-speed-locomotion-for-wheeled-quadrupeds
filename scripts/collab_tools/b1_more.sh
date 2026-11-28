#!/usr/bin/env bash
# Pick between B1 candidates: 6 more seeds (6-11) at 0 ms and 30 ms, then per-seed tables over all 12 seeds.
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; RITH=$H/rith; cd $H
OUT=speed/b1_pick.txt; : > $OUT
n=0
for L in "$@"; do
  P=$C/pkg_${L}_c70
  for lat in 0 30; do for s in 6 7 8 9 10 11; do
    O=speed/b1_ft/${L}_l${lat}_p0_s$s; rm -rf $O
    ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
        --policy $P/model_jit.pt --name p --leg-curve measured --no-plot --seed 0 --noise-seed $s --obs-noise 1 \
        --heading-hold line --cmd-vel max 0 0 --distance 100 --latency-ms $lat --out $H/$O > /dev/null 2>&1 ) &
    n=$((n+1)); [ $((n % 10)) -eq 0 ] && wait
  done; done
done
wait
$PY tools/b1_pick.py "$@" >> $OUT 2>&1
echo B1_PICK_DONE >> $OUT
cat $OUT
