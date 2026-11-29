#!/usr/bin/env bash
# Arm21Y (26 Nov, ChatGPT Round 92, the team lead's go): PPO + joint BC fine-tune of W3B-587 for a stepping turn in place.
# Usage: y_run.sh <Y0|Y1A|Y1B> <iterations> <num_envs> <run_name>
# Full resume from W3B-587 (actor, critic, optimizer); fixed LR 3e-5 forced after load; critic warm-up 10 updates.
cd $HOME/claude_stab
ARM=$1; IT=$2; NE=$3; RN=$4
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_w3b | tail -1)/model_587.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_Y_ANCHOR=$PWD/$CK XT_Y_BC=${XT_Y_BC:-1.0} XT_FORCE_LR_AFTER_LOAD=1
echo "start $RN ($ARM) from $CK $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21$ARM --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from $CK --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
