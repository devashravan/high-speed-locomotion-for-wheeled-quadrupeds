#!/usr/bin/env bash
# Mars: 2-update W2A smoke test from the clean own-fast-kept tree (~/claude_stab/kept_test), plus the task-build check.
cd $HOME/claude_stab/kept_test
CK=$HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-24_22-08-46_arm20g/model_395.pt
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
timeout 900 $HOME/venvs/dhav/bin/python ../tools/kept_check.py 2>&1 | grep -v -i warn | tail -4
export XT_W2A_TEACHER=$CK XT_W2A_BETA="0.5:1,0:5"
timeout 900 $HOME/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A \
  --device cuda:0 --num_envs 512 --num_steps_per_env 48 --max_iterations 2 --seed 1 --resume_from $CK --run_name kept_smoke \
  --logger tensorboard --headless > /tmp/kept_smoke.log 2>&1
echo "smoke exit $?"
grep -E "w2a_bc |w2a_mse_mid_post|Learning iteration|Traceback|Error" /tmp/kept_smoke.log | tail -6
rm -rf $HOME/claude_stab/kept_test/logs
