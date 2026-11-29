#!/usr/bin/env bash
# W2A (25 Nov, the team lead go, ChatGPT Round 86): command-relabelled BC + DAgger from Arm20g @395 (full resume), 75 updates,
# teacher = frozen @395 fed the calibrated forward command, beta 1.0 x15, 0.5 x15, 0.25 x15, 0 x30. No PPO step.
cd $HOME/claude_stab
CK=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-24_22-08-46_arm20g/model_395.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W2A_TEACHER=$PWD/$CK XT_W2A_BETA="1.0:15,0.5:15,0.25:15,0:30" XT_W2A_LR=3e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192
echo "start w2a from $CK $(date)" > w2a.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 75 --seed 42 --resume_from $CK --run_name w2a \
  --logger tensorboard --headless >> w2a.log 2>&1
echo "w2a exit $? $(date)" >> w2a.log
