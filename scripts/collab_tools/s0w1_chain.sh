#!/usr/bin/env bash
# Mars: Step 0 + W1 (25 Nov, the team lead's go). Full resume from Arm20g model_395, 200 updates, PPO LR 3e-5, with the pull-back
# passes weakened: sprint anchor off, standing imitation and obstacle anchor at 2e-6 (from 1e-5). Stage diagnostic on.
#   s0w1   = Arm21T2  (T1 overspeed penalty + 2.5-5 m/s hold lane)
#   s0ctl  = Arm21T2C (same lane, no overspeed term) -> separates the recipe effect from the reward
cd $HOME/claude_stab
CK=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-24_22-08-46_arm20g/model_395.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_A21_LR=3e-5 XT_FORCE_LR_AFTER_LOAD=1 XT_DISABLE_ANCHOR1=1 XT_STANDBC_LR=2e-6 XT_ANCHOR2_LR=2e-6 XT_STAGE_DIAG=1
JOBS=${*:-Arm21T2:s0w1 Arm21T2C:s0ctl}
for J in $JOBS; do
  T=${J%%:*}; N=${J##*:}
  echo "start $N task $T from $CK $(date)" > $N.log
  ~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-$T --device cuda:0 \
    --num_envs 4096 --num_steps_per_env 48 --max_iterations 200 --seed 42 --resume_from $CK --run_name $N \
    --logger tensorboard --headless >> $N.log 2>&1
  echo "$N exit $? $(date)" >> $N.log
done
echo S0W1_DONE $(date) >> s0w1_chain.log
