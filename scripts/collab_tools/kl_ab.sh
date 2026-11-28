#!/usr/bin/env bash
# A/B of the EstimatorPPO update order: 12 updates each, full resume from warm_entry59 model_119, FastV65.
set -u
cd "/d/inter iit/own-fast"; unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
CK="D:/inter iit/own-fast/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-23_04-19-18_warm_entry59/model_119.pt"
for ARM in "old true" "new false"; do
  set -- $ARM
  "$PY" -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV65 --device cuda:0 --num_envs 192 --max_iterations 12 --seed 42 --resume_from "$CK" --run_name "klab_$1" --estimator_before_ppo "$2" --logger tensorboard --headless > "/d/inter iit/collab/runs/klab_$1.log" 2>&1
  echo "[klab_$1] exit $?"
done
