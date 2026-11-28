#!/usr/bin/env bash
# Arm21S1 sprint-masked PPO + BC (26 Nov, ChatGPT Round 97). Init and BC teacher YS3-620.
# Usage: s1rl_run.sh <iterations> <num_envs> <run_name>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_ys3 | tail -1)/model_620.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_Y_ANCHOR=$PWD/$CK XT_Y_BC=${XT_Y_BC:-5.0} XT_FORCE_LR_AFTER_LOAD=1 XT_S_MASK=1
export XT_Y_FLAT=${XT_Y_FLAT:-0.4} XT_Y_ROUGH=0.0 XT_S_FRAC=${XT_S_FRAC:-0.7}
echo "start $RN from $CK $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21S1 --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from ${INIT_CK:-$CK} --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
