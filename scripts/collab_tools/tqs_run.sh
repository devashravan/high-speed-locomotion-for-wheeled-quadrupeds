#!/usr/bin/env bash
# TQS (26 Nov, the team lead: >= 95 % torque ideally 0 % of the time, <= 25 % ok; speed up to 6.5): constrained PPO on the
# R3D0b clone @718 (init + BC anchor lambda 0.2) with the judge's measured leg curve in the simulator (every env, exact
# nominal motor) and requested-torque costs (mean / worst shoulder from 0.85, mean / worst violation above 0.95 of the
# signed limit). R3D1 env otherwise: sprint U(6.8, 7.5), velocity reward, flight ceiling 0.47 (file), short stance,
# substep-peak impacts, posture / gaps. std 0.15 frozen, LR 3e-5, 20-update critic warm-up.
# Usage: tqs_run.sh <iterations> <num_envs> <run>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3
CK=$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-26_15-23-55_r3d0b/model_718.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_Y_ANCHOR=$CK XT_Y_BC=${XT_Y_BC:-0.2} XT_S_MASK=0 XT_FORCE_LR_AFTER_LOAD=1 XT_STD=${XT_STD:-0.15} XT_STD_FREEZE=1
export XT_Y_FLAT=0.0 XT_Y_ROUGH=0.0 XT_S_FRAC=1.0 XT_SX_START=7.5 XT_SX_MAX=7.5
export XT_S_CLIP=${XT_S_CLIP_OVR:-0} XT_S_WREQ=${XT_S_WREQ:-0} XT_S_REQTH=${XT_S_REQTH:-40} XT_S_WTH=45 XT_S_AUDIT=1 XT_S_LFTH=0.08 XT_S_FREF=450
export XT_S_WFL=4.0 XT_FLC_START=0.47 XT_FLC_FILE=$PWD/flc_$RN.txt XT_SX_WSTANCE=0.15 XT_SX_WAIR=0
export XT_TQW_MS=${XT_TQW_MS:-1.0} XT_TQW_WS=${XT_TQW_WS:-1.0} XT_TQW_MV=${XT_TQW_MV:-10.0} XT_TQW_WV=${XT_TQW_WV:-10.0}
[ -f flc_$RN.txt ] || echo 0.47 > flc_$RN.txt
echo "start $RN from $CK TQW ms $XT_TQW_MS ws $XT_TQW_WS mv $XT_TQW_MV wv $XT_TQW_WV $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQS --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from ${INIT_CK:-$CK} --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
