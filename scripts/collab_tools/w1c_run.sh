#!/usr/bin/env bash
# W1c (25 Nov, the team lead go): full resume from s0w1 model_594, 200 updates, Step 0 recipe (sprint anchor off, stand BC and
# obstacle anchor at 2e-6, PPO LR 3e-5), task Arm21W1C = T2 lane 2.5-5.5 + two-sided tracking cost, weight 2.0.
cd $HOME/claude_stab
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s0w1 | tail -1)/model_594.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_A21_LR=3e-5 XT_FORCE_LR_AFTER_LOAD=1 XT_DISABLE_ANCHOR1=1 XT_STANDBC_LR=2e-6 XT_ANCHOR2_LR=2e-6 XT_STAGE_DIAG=1
echo "start w1c from $CK $(date)" > w1c.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W1C --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 200 --seed 42 --resume_from $CK --run_name w1c \
  --logger tensorboard --headless >> w1c.log 2>&1
echo "w1c exit $? $(date)" >> w1c.log
