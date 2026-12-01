#!/usr/bin/env bash
# Mars side: the model card's command sweep for one policy file (xTerra's scripts/eval_policy_dhav1w.py, flat terrain,
# 8 s per command, 2.5 s transient discarded, measured leg curve): forward -1 .. 7 m/s, lateral +-0.5, yaw +-0.5 / +-1.
# Usage: card_eval.sh <label> <policy jit>     -> speed/card_<label>/{runs.csv,summary.csv}, speed/card_<label>.log
cd $HOME/claude_stab/evalhs
LAB=$1; POL=$2
OUT=$HOME/claude_stab/speed/card_$LAB; rm -rf $OUT $OUT.log
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONPATH=$PWD/scripts
~/venvs/dhav/bin/python scripts/eval_policy_dhav1w.py --policy $POL --label $LAB --terrain flat --axes forward lateral yaw \
  --vx -1.0 -0.5 0.0 0.5 1.0 2.0 3.0 4.0 5.0 6.0 7.0 --vy -0.5 0.5 --wz -1.0 -0.5 0.5 1.0 \
  --duration 8 --transient 2.5 --leg-curve measured --out $OUT > $OUT.log 2>&1
echo "$LAB exit $?" >> $OUT.log
find $OUT -name "*.png" -delete 2>/dev/null
