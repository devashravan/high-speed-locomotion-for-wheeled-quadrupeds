#!/usr/bin/env bash
# Mars: 2-update W3A smoke test (posture distillation onto W2A @469, rear hip k 0.75 / 0.12 rad).
cd $HOME/claude_stab
CK=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_w2a | tail -1)/model_469.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export XT_W3A_TEACHER=$PWD/$CK XT_W3A_K="0,0,0.75,0.12" XT_W2A_BETA="0.5:1,0:5" XT_W2A_LR=1e-5
timeout 900 $HOME/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W3A \
  --device cuda:0 --num_envs 512 --num_steps_per_env 48 --max_iterations 2 --seed 1 --resume_from $CK --run_name w3a_smoke \
  --logger tensorboard --headless > /tmp/w3a_smoke.log 2>&1
echo "smoke exit $?"
grep -E "w3a_|Learning iteration|Traceback|Error" /tmp/w3a_smoke.log | tail -14
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_w3a_smoke
