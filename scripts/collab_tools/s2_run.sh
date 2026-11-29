#!/usr/bin/env bash
# Arm21S2 dedicated sprint expert (26 Nov, ChatGPT Round 98, the team lead's go). Init YS3-620, no BC, flat only, sprint
# U(6.5, 6.8), std 0.12 frozen, monotonic velocity reward, constraints. Usage: s2_run.sh <iterations> <num_envs> <run>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_ys3 | tail -1)/model_620.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_Y_ANCHOR=$PWD/$CK XT_Y_BC=0.0 XT_S_MASK=0 XT_FORCE_LR_AFTER_LOAD=1 XT_STD=${XT_STD:-0.12} XT_STD_FREEZE=1
export XT_Y_FLAT=0.0 XT_Y_ROUGH=0.0 XT_S_FRAC=1.0 XT_S_VLO=${XT_S_VLO:-6.5} XT_S_VHI=${XT_S_VHI:-6.8}
export XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=40 XT_S_WOVER=0.25 XT_S_AUDIT=1
echo "start $RN from $CK $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21S2 --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from ${INIT_CK:-$CK} --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
