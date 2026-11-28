#!/usr/bin/env bash
# Objective B step 1a diagnosis (no training): where does the 30 ms failure of a1e_919 (cap 7) start?
#  delay ladder 10 / 20 ms at max command, speed ladder 3 / 4 / 5 m/s at 30 ms; 3 seeds; then the self-collision keys.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; RITH=$PWD/rith; OUT=speed/b1_diag.txt
: > $OUT
U=$C/pkg_a1e_919_c70/model_jit.pt
run() {  # run <tag> <cmd> <lat> <seed>
  O=speed/b1_diag/$1_s$4; rm -rf $O
  ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
      --policy $U --name p --leg-curve measured --no-plot --seed 0 --noise-seed $4 --obs-noise 1 --heading-hold line \
      --cmd-vel $2 0 0 --distance 100 --latency-ms $3 --out $HOME/claude_stab/$O > /dev/null 2>&1 ) &
}
for s in 0 1 2; do
  run l10_vmax max 10 $s; run l20_vmax max 20 $s; run l30_v3 3 30 $s; run l30_v4 4 30 $s; run l30_v5 5 30 $s
done
wait
$PY tools/delay_diag.py >> $OUT 2>&1
echo "B1_DIAG_DONE $(date +%H:%M)" >> $OUT
cat $OUT
