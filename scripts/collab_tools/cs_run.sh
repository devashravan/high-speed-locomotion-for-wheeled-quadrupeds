#!/usr/bin/env bash
# Mars: CleanScratch-1 training from random weights (no warm start).
# Usage: cs_run.sh <run_name> [iterations=1500] [num_envs=4096] [resume_checkpoint]
cd $HOME/claude_stab
export PYTHONPATH=$HOME/claude_stab MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XT_STAGE=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
RESUME=""
if [ -n "${4:-}" ]; then RESUME="--resume_from $4"; fi
# show the run in the CleanScratch TensorBoard (tmux claude_tb, port 6016) as soon as its folder exists
(for i in $(seq 60); do D=$(ls -d $HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$1 2>/dev/null | tail -1); if [ -n "$D" ]; then mkdir -p $HOME/claude_stab/tb_cs; ln -sfn "$D" $HOME/claude_stab/tb_cs/$1; break; fi; sleep 5; done) &
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-CleanScratch1 --device cuda:0 --num_envs ${3:-4096} --num_steps_per_env 48 --max_iterations ${2:-1500} --seed 42 $RESUME --run_name $1 --logger tensorboard --headless > $1.log 2>&1
echo "$1 exit $?" >> $1.log
