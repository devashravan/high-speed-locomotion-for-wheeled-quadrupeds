#!/usr/bin/env bash
# TQ1 (26 Nov, the team lead "Yes, start TQ1", ChatGPT Round 101): torque-projected BC + DAgger of YS3-620 onto itself.
# Labels = YS3-620 actions projected into the 95 %-rule envelope with margin (legs: measured curve x 0.92; wheels: DC line
# x 0.85). Env = Arm21Y0 (YS3's env, yaw lane on 40 % of flat tiles). beta 1.0 x10, 0.5 x10, 0.25 x10, 0 x30; LR 1e-5.
# Usage: tq1_run.sh <iterations> <num_envs> <run>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_ys3 | tail -1)/model_620.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W3A_TEACHER=$PWD/$CK XT_TQ_MARGIN=${XT_TQ_MARGIN:-0.08} XT_TQ_WMARGIN=${XT_TQ_WMARGIN:-0.15}
export XT_W2A_BETA="${XT_W2A_BETA:-1.0:10,0.5:10,0.25:10,0:30}" XT_W2A_LR=${XT_W2A_LR:-1e-5} XT_W2A_EPOCHS=3 XT_W2A_MB=8192
export XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0
echo "start $RN init ${INIT_CK:-$CK} TQ margins legs $XT_TQ_MARGIN wheels $XT_TQ_WMARGIN $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQ1 --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from ${INIT_CK:-$CK} --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
