#!/usr/bin/env bash
# W1d (25 Nov, the team lead go): full resume from s0w1 model_594, 200 updates, Step 0 recipe (sprint anchor off, stand BC and
# obstacle anchor at 2e-6, PPO LR 3e-5), task Arm21W1D = W1c with the underspeed side open above 5.5 (target cap 6.0).
cd $HOME/claude_stab
until grep -q "w1c exit" w1c.log 2>/dev/null; do sleep 30; done
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s0w1 | tail -1)/model_594.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_A21_LR=3e-5 XT_FORCE_LR_AFTER_LOAD=1 XT_DISABLE_ANCHOR1=1 XT_STANDBC_LR=2e-6 XT_ANCHOR2_LR=2e-6 XT_STAGE_DIAG=1
echo "start w1d from $CK $(date)" > w1d.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W1D --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 200 --seed 42 --resume_from $CK --run_name w1d \
  --logger tensorboard --headless >> w1d.log 2>&1
echo "w1d exit $? $(date)" >> w1d.log
