#!/usr/bin/env bash
# TQFit (26 Nov, ChatGPT Round 103): BC of clone @718 legs + 4-substep torque-matched wheel targets, recorded in a
# training env with every motor at 90 % of nominal; student init = TQWA @750 (wheel fix inside). Teacher-driven only
# (beta 1) at first; teacher noise x0.3; wheel loss x2; LR 1e-5; checkpoints every 5. Usage: tqf_run.sh <it> <envs> <run>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3
TEACH=$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-26_15-23-55_r3d0b/model_718.pt
INIT=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqwa | tail -1)/model_750.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W3A_TEACHER=$TEACH XT_TQ_WWHEEL=${XT_TQ_WWHEEL:-2.0} XT_TQF_ENV=${XT_TQF_ENV:-0.90} XT_TQF_NOISE=${XT_TQF_NOISE:-0.3}
export XT_W2A_BETA="${XT_W2A_BETA:-1.0:20}" XT_W2A_LR=1e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192
export XT_Y_FLAT=0.0 XT_Y_ROUGH=0.0 XT_S_FRAC=1.0 XT_SX_START=7.0 XT_SX_MAX=7.0 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_AUDIT=0
export XT_FLC_FILE=$PWD/flc_$RN.txt
[ -f flc_$RN.txt ] || echo 0.47 > flc_$RN.txt
echo "start $RN init $INIT teacher $TEACH env $XT_TQF_ENV $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQF --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from $INIT --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
