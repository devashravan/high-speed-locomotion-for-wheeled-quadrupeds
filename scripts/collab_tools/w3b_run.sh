#!/usr/bin/env bash
# W3B (26 Nov, ChatGPT Round 89 W3B-1 result): distil W3A @528 + rear hip correction 0.25 / 0.08 rad (no launch layer;
# W3A already carries the launch fix) into W3A, full resume. Same recipe as W3A: beta 1.0 x10, 0.5 x10, 0.25 x10, 0 x30,
# BC LR 1e-5, 3 epochs, minibatch 8192, no PPO. The W3B-2 front-forward variants lowered D+E (30-31 vs 33 /41) -> dropped.
cd $HOME/claude_stab
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_w3a | tail -1)/model_528.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W3A_TEACHER=$PWD/$CK XT_W3A_K="0,0,0.25,0.08" XT_W3A_LAUNCH=""
export XT_W2A_BETA="1.0:10,0.5:10,0.25:10,0:30" XT_W2A_LR=1e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192
echo "start w3b from $CK $(date)" > w3b.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W3A --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 60 --seed 42 --resume_from $CK --run_name w3b \
  --logger tensorboard --headless >> w3b.log 2>&1
echo "w3b exit $? $(date)" >> w3b.log
