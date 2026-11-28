#!/usr/bin/env bash
# Mars: tools/run_task.sh with the seed as an argument (replicates of a control). Everything else identical.
# Usage: run_task_seed.sh <TaskSuffix> <run_name> <iterations> <seed>
cd $HOME/claude_stab
export PYTHONPATH=$HOME/claude_stab MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XT_STAGE=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-$1 --device cuda:0 --num_envs 4096 --num_steps_per_env 48 --max_iterations $3 --seed $4 --warm_start ckpt/pkg_stab2_250_cap6/model_250.pt --run_name $2 --logger tensorboard --headless > $2.log 2>&1
echo "$2 exit $?" >> $2.log
