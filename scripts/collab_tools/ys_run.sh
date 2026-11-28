#!/usr/bin/env bash
# W4-Y stepping-turn distillation (26 Nov, ChatGPT Round 93 Route B): BC + DAgger of the teacher W3B + scripted
# trot-in-place layer (turn_teacher.py sti_2: T 0.4, lift 60 mm, sweep k 1.5, balance 1.0, wheels 0, W3B told 1.3 x yaw
# and -1.0 x its own velocity) onto W3B-587, full resume. Yaw-in-place lane on flat tiles only (validated domain).
# beta 1.0 x10, 0.5 x10, 0.25 x10, 0 x30; LR 1e-5, 3 epochs, minibatch 8192; loss 2 x protected + 1 x yaw.
cd $HOME/claude_stab
RN=${1:-ys}
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_w3b | tail -1)/model_587.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W3A_TEACHER=$PWD/$CK XT_W3A_LAUNCH="" XT_ST="${XT_ST:-0.4,1.0,0.06,1.5,1.0,1.0,1.3,1.0}"
export XT_W2A_BETA="${XT_W2A_BETA:-1.0:10,0.5:10,0.25:10,0:30}" XT_W2A_LR=1e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192
export XT_Y_FLAT=1.0 XT_Y_ROUGH=0.0
echo "start $RN init ${INIT_CK:-$CK} protected-teacher $CK ST=$XT_ST $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21YS --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 60 --seed 42 --resume_from ${INIT_CK:-$CK} --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
echo "$RN exit $? $(date)" >> $RN.log
