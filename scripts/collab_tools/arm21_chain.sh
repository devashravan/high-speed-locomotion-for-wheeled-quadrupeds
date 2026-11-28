#!/usr/bin/env bash
# Mars: Arm21 night chain (ChatGPT Round 68). Matched control (Arm20g task) then Branch L (Arm21L), each a FULL resume
# from Arm20g model_395 (weights, optimizer, terrain rows, speed cap), 100 updates, same seed. Sequential on one GPU.
# Usage: arm21_chain.sh [tasks...]  default: "Arm20g:a21ctl Arm21L:a21l"
cd $HOME/claude_stab
CK=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-24_22-08-46_arm20g/model_395.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
JOBS=${@:-"Arm20g:a21ctl Arm21L:a21l"}
for J in $JOBS; do
  T=${J%%:*}; N=${J##*:}
  echo "start $N task $T from $CK $(date)" > $N.log
  ~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-$T --device cuda:0 \
    --num_envs 4096 --num_steps_per_env 48 --max_iterations 100 --seed 42 --resume_from $CK --run_name $N \
    --logger tensorboard --headless >> $N.log 2>&1
  echo "$N exit $? $(date)" >> $N.log
done
echo "A21CHAIN_DONE $(date)" >> a21chain.log
