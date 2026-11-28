#!/usr/bin/env bash
# train_and_check.sh <task_suffix> <donor .pt> <run_name> <iterations> [extra train args...]
# Trains on the laptop GPU (192 envs) in D:\inter iit\own-fast, then quick-speed-checks the final export.
set -u
T="$1"; D="$2"; N="$3"; I="$4"; shift 4
cd "/d/inter iit/own-fast"
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
LOG="/d/inter iit/collab/runs/$N.log"; mkdir -p "/d/inter iit/collab/runs"
"$PY" -u scripts/mjlab/train.py --task "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-$T" --device cuda:0 --num_envs 192 --max_iterations "$I" --seed 42 --warm_start "$D" --run_name "$N" --logger tensorboard --headless "$@" > "$LOG" 2>&1
echo "[$N] train exit $?"
R="$PWD/$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_"$N" | tail -1)"
J=$(ls "$R"/model_*_jit.pt | sed 's/.*model_\([0-9]*\)_jit.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)
echo "[$N] run dir $R, final $J"
bash "/d/inter iit/collab/tools/quick_speed.sh" "$J" "/d/inter iit/collab/speed/$N" 2>&1 | grep -v "^$"
