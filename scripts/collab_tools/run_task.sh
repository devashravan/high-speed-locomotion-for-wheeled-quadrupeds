#!/usr/bin/env bash
# Mars: one training run from Stab2-250, same seed and warm start as the measured-law controls.
# Usage: run_task.sh <TaskSuffix> <run_name> [iterations]
cd $HOME/claude_stab
export PYTHONPATH=$HOME/claude_stab MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XT_STAGE=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-$1 --device cuda:0 --num_envs 4096 --num_steps_per_env 48 --max_iterations ${3:-175} --seed 42 --warm_start ckpt/pkg_stab2_250_cap6/model_250.pt --run_name $2 --logger tensorboard --headless > $2.log 2>&1
echo "$2 exit $?" >> $2.log
