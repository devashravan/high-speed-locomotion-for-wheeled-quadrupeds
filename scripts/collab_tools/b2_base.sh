#!/usr/bin/env bash
# Objective B2 step 1: push response of a candidate (PS push 250 N x 0.1 s, 3 alternating sides, cap 7, flat 100 m,
# 6 seeds) at 0 / 10 / 20 / 30 ms. -> speed/b2_base_<label>.txt   Usage: b2_base.sh <label>
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; RITH=$H/rith; cd $H
L=$1; P=$C/pkg_${L}_c70; OUT=speed/b2_base_$L.txt; : > $OUT
n=0
for lat in 0 10 20 30; do for s in 0 1 2 3 4 5; do
  O=speed/b2_push/${L}_l${lat}_p250_s$s; rm -rf $O
  ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
      --policy $P/model_jit.pt --name p --leg-curve measured --no-plot --seed 0 --noise-seed $s --obs-noise 1 \
      --heading-hold line --cmd-vel max 0 0 --distance 100 --latency-ms $lat \
      --push-force 250 --push-dur 0.1 --push-count 3 --push-side alternate --out $H/$O > /dev/null 2>&1 ) &
  n=$((n+1)); [ $((n % 8)) -eq 0 ] && wait
done; done
wait
XT_LATS=0,10,20,30 $PY tools/delay_cmp.py speed/b2_push $L 2>&1 | grep -v " 0 |" >> $OUT
echo B2_BASE_DONE >> $OUT
cat $OUT
