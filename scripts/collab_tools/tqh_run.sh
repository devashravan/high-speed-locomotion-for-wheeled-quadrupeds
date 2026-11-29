#!/usr/bin/env bash
# TQW-H0 / H1 (26 Nov, ChatGPT Round 102 Stage B, the team lead's plan steps 3-4): coordinated sprint PPO from the TQW Stage A
# checkpoint (wheel fix inside the network). Substep requested-torque tracking: adaptive per-joint occupancy (target
# 30 %), sustained cost (>= 98 % for > 40 ms), leg-extension cost; old shoulder / run / wheel-request costs off;
# violation costs x1; sprint U(6.5, 7.2); flight ceiling 0.47; LR 1e-5; std 0.12 frozen; BC anchor 0.2 to the Stage A
# checkpoint. H1: XT_TQH_WH1 > 0 adds the rear-thigh swing-braking cost.
# Usage: tqh_run.sh <iterations> <num_envs> <run> <init .pt>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3; CK=$4
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_Y_ANCHOR=$CK XT_Y_BC=${XT_Y_BC:-0.2} XT_S_MASK=0 XT_FORCE_LR_AFTER_LOAD=1 XT_STD=${XT_STD:-0.12} XT_STD_FREEZE=1
export XT_PPO_LR=${XT_PPO_LR:-1e-5} XT_PPO_FREEZE=${XT_PPO_FREEZE:-20}
export XT_Y_FLAT=0.0 XT_Y_ROUGH=0.0 XT_S_FRAC=1.0 XT_SX_START=7.2 XT_SX_MAX=7.2
export XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 XT_S_AUDIT=1 XT_S_LFTH=0.08 XT_S_FREF=450
export XT_S_WFL=4.0 XT_FLC_START=0.47 XT_FLC_FILE=$PWD/flc_$RN.txt XT_SX_WSTANCE=0.15 XT_SX_WAIR=0
export XT_TQW_MS=0 XT_TQW_WS=0 XT_TQW_MV=10.0 XT_TQW_WV=10.0 XT_TQW_MR=0 XT_TQW_WR=0 XT_TQ_WRTD=${XT_TQ_WRTD:-0}
[ -f flc_$RN.txt ] || echo 0.47 > flc_$RN.txt
echo "start $RN from $CK H1 ${XT_TQH_WH1:-0} $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQH --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from $CK --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
