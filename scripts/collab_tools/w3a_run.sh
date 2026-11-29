#!/usr/bin/env bash
# W3A (25 Nov, the team lead: hips 0.5 + 0.25 + launch): posture distillation onto W2A @469 (full resume), 60 updates.
# Teacher = frozen W2A + hip layer (front k 0.25 / 0.08 rad, rear k 0.5 / 0.08) + launch layer (pitch kp 0.7, cap 6 deg,
# 25 mm; front wheels forward), parity with the evaluator-tested combo wrapper 1e-7. beta 1.0 x10, 0.5 x10, 0.25 x10,
# 0 x30; BC LR 1e-5, 3 epochs, minibatch 8192; no PPO.
cd $HOME/claude_stab
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_w2a | tail -1)/model_469.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W3A_TEACHER=$PWD/$CK XT_W3A_K="0.25,0.08,0.5,0.08" XT_W3A_LAUNCH="0.7,6,0.025"
export XT_W2A_BETA="1.0:10,0.5:10,0.25:10,0:30" XT_W2A_LR=1e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192
echo "start w3a from $CK $(date)" > w3a.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W3A --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 60 --seed 42 --resume_from $CK --run_name w3a \
  --logger tensorboard --headless >> w3a.log 2>&1
echo "w3a exit $? $(date)" >> w3a.log
