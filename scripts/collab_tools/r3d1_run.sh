#!/usr/bin/env bash
# R3D1 constrained PPO on the R3D0b Robust3 clone (26 Nov, ChatGPT Rounds 99-100): lower airtime and landing loads while
# holding >= 6.5 m/s held / <= 17.0 s dash in the evaluator. Init + fixed BC anchor (lambda XT_Y_BC 0.2) = r3d0b @718.
# Mostly flat, sprint U(6.8, 7.5), monotonic velocity reward, NO airtime reward; flight cost 4 / extra 2 (both one-sided)
# above the training ceiling read from flc_<run>.txt (I lower it only after evaluator checkpoints pass); single flight
# > 80 ms; short stance < 70 ms; substep-peak impacts (per wheel > 450 N, summed > 3.5 mg); wheel speed > 40 rad/s;
# hips / posture / gaps as YS3. std 0.15 frozen, LR 3e-5, 20-update critic warm-up.
# Usage: r3d1_run.sh <iterations> <num_envs> <run>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3
CK=$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-26_15-23-55_r3d0b/model_718.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_Y_ANCHOR=$CK XT_Y_BC=${XT_Y_BC:-0.2} XT_S_MASK=0 XT_FORCE_LR_AFTER_LOAD=1 XT_STD=${XT_STD:-0.15} XT_STD_FREEZE=${XT_STD_FREEZE:-1}
export XT_Y_FLAT=0.0 XT_Y_ROUGH=0.0 XT_S_FRAC=1.0 XT_SX_START=7.5 XT_SX_MAX=7.5
export XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=40 XT_S_WOVER=0.25 XT_S_AUDIT=1 XT_S_LFTH=0.08 XT_S_FREF=${XT_S_FREF:-450}
export XT_S_WFL=${XT_S_WFL:-4.0} XT_FLC_START=${XT_FLC_START:-0.47} XT_FLC_FILE=$PWD/flc_$RN.txt
export XT_SX_WSTANCE=${XT_SX_WSTANCE:-0.15} XT_SX_WAIR=0
[ -f flc_$RN.txt ] || echo $XT_FLC_START > flc_$RN.txt
echo "start $RN from $CK $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21R3D1 --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from ${INIT_CK:-$CK} --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
