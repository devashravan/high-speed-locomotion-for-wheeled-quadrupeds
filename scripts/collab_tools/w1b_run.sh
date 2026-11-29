#!/usr/bin/env bash
# W1b (25 Nov, the team lead's go): full resume from s0w1 model_594, 200 updates, Step 0 recipe (sprint anchor off, stand BC and
# obstacle anchor at 2e-6, PPO LR 3e-5), task Arm21T2B = T2 command lane + overspeed cost on every moving sample, weight 2.0.
cd $HOME/claude_stab
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s0w1 | tail -1)/model_594.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_A21_LR=3e-5 XT_FORCE_LR_AFTER_LOAD=1 XT_DISABLE_ANCHOR1=1 XT_STANDBC_LR=2e-6 XT_ANCHOR2_LR=2e-6 XT_STAGE_DIAG=1
echo "start w1b from $CK $(date)" > w1b.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21T2B --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 200 --seed 42 --resume_from $CK --run_name w1b \
  --logger tensorboard --headless >> w1b.log 2>&1
echo "w1b exit $? $(date)" >> w1b.log
