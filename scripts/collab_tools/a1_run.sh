#!/usr/bin/env bash
# Objective A1 (27 Nov, the team lead "Yes, train baseline"): BC + DAgger of YS3-620 + the sprint-gated knee wrapper s15
# (swing brake 0.05,0.15,0.30,0.02,15 N m; rear thigh +0.03 / rear calf -0.08; whole wrapper off below a 5.0 m/s forward
# command, full above 6.0) onto YS3-620. Env = Arm21S1 (YS3's env + flat sprint cohort U(5.0, 7.2) on half the eligible
# flat envs, yaw lane on 40 % of flat tiles). beta 1.0 x10, 0.5 x10, 0.25 x10, 0 x30; LR 1e-5; no PPO; save every 10.
# Usage: a1_run.sh <iterations> <num_envs> <run>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3
CK=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_ys3 | tail -1)/model_620.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W3A_TEACHER=$CK XT_KG_GUARD=${XT_KG_GUARD:-0.05,0.15,0.30,0.02,15} XT_KG_OFFS=${XT_KG_OFFS:-0.03,-0.08,0,0}
export XT_KG_GATE=${XT_KG_GATE:-5.0,6.0} XT_KG_WLEG=${XT_KG_WLEG:-2.0} XT_KG_NOISE=${XT_KG_NOISE:-0.0}
export XT_W2A_BETA="${XT_W2A_BETA:-1.0:10,0.5:10,0.25:10,0:30}" XT_W2A_LR=${XT_W2A_LR:-1e-5} XT_W2A_EPOCHS=3 XT_W2A_MB=8192
export XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=${XT_S_FRAC:-0.5} XT_S_VLO=${XT_S_VLO:-5.0} XT_S_VHI=${XT_S_VHI:-7.2}
export XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45
echo "start $RN init $CK guard $XT_KG_GUARD offs $XT_KG_OFFS gate $XT_KG_GATE $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjA1 --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from ${XT_A1_INIT:-$CK} --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
RC=$?
echo "$RN exit $RC $(date)" >> $RN.log
exit $RC
