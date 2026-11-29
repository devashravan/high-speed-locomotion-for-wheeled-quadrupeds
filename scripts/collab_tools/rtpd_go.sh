#!/usr/bin/env bash
# RTPD (26 Nov, the team lead "Yes, distil the push"): BC + DAgger of H1 @925 + 6 N m rear-thigh push onto H1 @925.
# Env Arm21TQS (sprint U(6.3, 7.0), measured legs). beta 1.0 x10, 0.5 x10, 0 x20; LR 1e-5; no PPO.
# Usage: rtpd_go.sh <iterations> <num_envs> <run>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3
CK=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqh1 | tail -1)/model_925.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W3A_TEACHER=$CK XT_RTP_DTAU=${XT_RTP_DTAU:-6.0} XT_RTP_WON=1.0 XT_RTP_MARGIN=0.08 XT_RTP_WTHIGH=2.0
export XT_W2A_BETA="1.0:10,0.5:10,0:20" XT_W2A_LR=1e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192
export XT_Y_FLAT=0.0 XT_Y_ROUGH=0.0 XT_S_FRAC=1.0 XT_SX_START=7.0 XT_SX_MAX=7.0 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_AUDIT=0
export XT_FLC_FILE=$PWD/flc_$RN.txt
[ -f flc_$RN.txt ] || echo 0.47 > flc_$RN.txt
echo "start $RN from $CK push $XT_RTP_DTAU N m $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21RTPD --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from $CK --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
