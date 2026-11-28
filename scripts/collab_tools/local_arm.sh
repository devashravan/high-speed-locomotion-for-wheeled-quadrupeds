#!/usr/bin/env bash
# Laptop GPU: one arm from Stab2-250, the same call as Mars tools/run_task.sh except the batch (192 envs: host RAM).
# Usage: local_arm.sh <TaskSuffix> <run_name> [iterations] [envs]
# Log: D:/inter iit/collab/runs/<run_name>.log ; run dir printed at the end.
set -u
T="$1"; N="$2"; I="${3:-175}"; E="${4:-192}"
cd "/d/inter iit/own-fast"
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 XT_STAGE=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
D="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/stab2_250_cap6/model_250.pt"
LOG="/d/inter iit/collab/runs/$N.log"; mkdir -p "/d/inter iit/collab/runs"
"$PY" -u scripts/mjlab/train.py --task "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-$T" --device cuda:0 \
  --num_envs "$E" --num_steps_per_env 48 --max_iterations "$I" --seed 42 --warm_start "$D" --run_name "$N" \
  --logger tensorboard --headless > "$LOG" 2>&1
echo "$N exit $?" >> "$LOG"
R="$PWD/$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_"$N" | tail -1)"
echo "[$N] run dir $R"; ls "$R" | grep -c "_jit.pt"
