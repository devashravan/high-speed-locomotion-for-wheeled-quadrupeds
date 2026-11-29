#!/usr/bin/env bash
# R3D sprint-donor distillation (26 Nov, the team lead "Yes, switch"): BC + DAgger onto YS3-620; labels YS3-620 everywhere,
# 0.85 x Robust3 under the sprint gate (cmd vx >= 6.25, straight). Env = Arm21S1 (YS3 env + flat sprint cohort
# U(6.3, 7.2) on half the eligible flat envs, yaw lane on 40 % of flat tiles, no wheel clip).
# Usage: r3d_run.sh <iterations> <num_envs> <run>
cd $HOME/claude_stab
IT=$1; NE=$2; RN=$3
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_ys3 | tail -1)/model_620.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W3A_TEACHER=$PWD/$CK XT_R3_JIT=$PWD/ckpt/pkg_robust3/model_1000_jit.pt
export XT_R3_SCALE=${XT_R3_SCALE:-0.85} XT_R3_VON=${XT_R3_VON:-6.25} XT_R3_BAND=${XT_R3_BAND:-0} XT_R3_LP=${XT_R3_LP:-2.0} XT_R3_LS=${XT_R3_LS:-1.0}
export XT_W2A_BETA="${XT_W2A_BETA:-1.0:10,0.5:10,0.25:10,0:30}" XT_W2A_LR=${XT_W2A_LR:-1e-5} XT_W2A_EPOCHS=${XT_W2A_EPOCHS:-3} XT_W2A_MB=8192
export XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=${XT_S_FRAC:-0.5} XT_S_VLO=${XT_S_VLO:-6.3} XT_S_VHI=${XT_S_VHI:-7.2}
export XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45
echo "start $RN init ${INIT_CK:-$CK} teacher YS3 + R3 x$XT_R3_SCALE von $XT_R3_VON $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21R3D --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from ${INIT_CK:-$CK} --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
