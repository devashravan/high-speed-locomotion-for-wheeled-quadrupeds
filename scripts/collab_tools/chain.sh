#!/usr/bin/env bash
# chain.sh <start checkpoint .pt> <tag> : resume through FastV65 / FastV70 / FastV75, speed-check each stage's final export.
set -u
CK="$1"; TAG="$2"
cd "/d/inter iit/own-fast"; unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
for ST in "FastV65 300" "FastV70 400" "FastV75 400"; do
  set -- $ST; T=$1; I=$2; N="${TAG}_$T"
  "$PY" -u scripts/mjlab/train.py --task "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-$T" --device cuda:0 --num_envs 192 --max_iterations "$I" --seed 42 --resume_from "$CK" --run_name "$N" --logger tensorboard --headless > "/d/inter iit/collab/runs/$N.log" 2>&1
  echo "[$N] train exit $? $(date +%H:%M)"
  R="$PWD/$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_"$N" | tail -1)"
  J=$(ls "$R"/model_*_jit.pt | sed 's/.*model_\([0-9]*\)_jit.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)
  CK="${J%_jit.pt}.pt"
  echo "[$N] final $J"
  bash "/d/inter iit/collab/tools/quick_speed.sh" "$J" "/d/inter iit/collab/speed/$N" 2>&1 | grep -v "^$"
done
echo "CHAIN_DONE $(date +%H:%M)"
