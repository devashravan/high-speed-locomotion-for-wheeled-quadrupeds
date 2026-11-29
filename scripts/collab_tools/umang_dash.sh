#!/usr/bin/env bash
# Quick check of teammate C's model_200 (history 50, deploy cap 5.9): 100 m standing dash at commands 6.0 and 6.5,
# judge-style evaluator (measured leg curve, obs noise 1, seed 0, line hold).
cd $HOME/claude_stab/rith
P=$HOME/claude_stab/ckpt/pkg_umang200/model_200.pt
export PYTHONPATH=$PWD MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1
for V in 6.0 6.5; do
  ~/venvs/dhav/bin/python scripts/eval_scenario_dhav1w.py --policy $P --name umang_$V --leg-curve measured --no-plot \
    --seed 0 --noise-seed 0 --obs-noise 1 --heading-hold line --cmd-vel $V 0 0 --distance 100 \
    --out $HOME/claude_stab/speed/umang/dash_$V > $HOME/claude_stab/speed/umang/dash_$V.log 2>&1 &
done
wait
for V in 6.0 6.5; do echo "== cmd $V"; grep -iE "WARN|dash|fell|self|100 m|time|error" $HOME/claude_stab/speed/umang/dash_$V.log | tail -8; done
