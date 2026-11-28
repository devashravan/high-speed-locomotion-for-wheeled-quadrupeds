#!/usr/bin/env bash
# stage.sh <task suffix> <iterations> <resume .pt> <run_name> [extra train args] : one full-resume stage + quick_speed.
set -u
T="$1"; I="$2"; CK="$3"; N="$4"; shift 4
cd "/d/inter iit/own-fast"; unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
"$PY" -u scripts/mjlab/train.py --task "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-$T" --device cuda:0 --num_envs 192 --max_iterations "$I" --seed 42 --resume_from "$CK" --run_name "$N" --logger tensorboard --headless "$@" > "/d/inter iit/collab/runs/$N.log" 2>&1
RC=$?; echo "[$N] train exit $RC $(date +%H:%M)"; [ $RC -ne 0 ] && exit 1
R="$PWD/$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_"$N" | tail -1)"
J=$(ls "$R"/model_*_jit.pt | sed 's/.*model_\([0-9]*\)_jit.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)
echo "[$N] final $J"
bash "/d/inter iit/collab/tools/quick_speed.sh" "$J" "/d/inter iit/collab/speed/$N" 2>&1 | grep -v "^$"
echo "STAGE_DONE $N $(date +%H:%M)"
