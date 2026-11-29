#!/usr/bin/env bash
# TQW Stage A (26 Nov, ChatGPT Round 102, the team lead "Yes, step 2"): wheel-only projected BC + DAgger of the R3D0b clone
# @718 onto itself. Legs = teacher; wheels = teacher wheel actions projected to <= 90 % of the DC line at the current
# wheel speed; wheel loss x2. Env = Arm21TQS (sprint lane U(6.3, 7.0), measured legs on every env). beta 1.0 x10,
# 0.5 x10, 0 x20; LR 1e-5; no PPO. Usage: tqw_run.sh <iterations> <num_envs> <run>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3
CK=$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-26_15-23-55_r3d0b/model_718.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W3A_TEACHER=$CK XT_TQ_WMARGIN=${XT_TQ_WMARGIN:-0.10} XT_TQ_WWHEEL=${XT_TQ_WWHEEL:-2.0}
export XT_W2A_BETA="${XT_W2A_BETA:-1.0:10,0.5:10,0:20}" XT_W2A_LR=${XT_W2A_LR:-1e-5} XT_W2A_EPOCHS=3 XT_W2A_MB=8192
export XT_Y_FLAT=0.0 XT_Y_ROUGH=0.0 XT_S_FRAC=1.0 XT_SX_START=7.0 XT_SX_MAX=7.0 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_AUDIT=0
export XT_FLC_FILE=$PWD/flc_$RN.txt
[ -f flc_$RN.txt ] || echo 0.47 > flc_$RN.txt
echo "start $RN init ${INIT_CK:-$CK} wheel margin $XT_TQ_WMARGIN $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQW --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from ${INIT_CK:-$CK} --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
