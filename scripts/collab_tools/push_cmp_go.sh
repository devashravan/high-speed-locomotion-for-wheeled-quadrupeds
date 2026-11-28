#!/usr/bin/env bash
# Same push ladder as umang_test.sh for our latest policy (a1c_739 at cap 6.0), then the disturbance table for all three.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; RITH=$PWD/rith
P=$C/pkg_a1c_739_c60; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_ys3_620_c60/params $P/; cp $C/pkg_a1c_739_c70/model_jit.pt $P/
for F in "250 0.1" "350 0.1" "450 0.1" "450 0.2"; do
  set -- $F
  for s in 0 1 2 3 4 5; do
    O=speed/um_push/a1c739_f$1_d$2_s$s
    [ -f $O/metrics.json ] && continue
    ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
        --policy $P/model_jit.pt --name p --leg-curve measured --no-plot --seed 0 --noise-seed $s --obs-noise 1 \
        --heading-hold line --cmd-vel max 0 0 --distance 100 --push-force $1 --push-dur $2 --push-count 3 \
        --push-side alternate --out $HOME/claude_stab/$O > /dev/null 2>&1 ) &
  done
  wait
done
$PY tools/push_cmp.py speed/um_push umang a1c739 ys3c60
