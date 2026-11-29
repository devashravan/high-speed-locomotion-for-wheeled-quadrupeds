#!/usr/bin/env bash
# soup_chain.sh <tag> : the team lead's soup (13500+14799+17000) -> FastV65 (warm start, critic warm-up 50 updates,
# 300 updates) -> FastV70 (full resume, mixed finish, 300 updates). quick_speed after each stage.
set -u
TAG="$1"
cd "/d/inter iit/own-fast"; unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
SOUP="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/soups/soup_13500_14799_17000.pt"
last_ckpt() { local R; R="$PWD/$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_"$1" | tail -1)"; ls "$R"/model_*_jit.pt | sed 's/.*model_\([0-9]*\)_jit.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-; }

N="${TAG}_FastV65"
"$PY" -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV65 --device cuda:0 --num_envs 192 --max_iterations 300 --seed 42 --warm_start "$SOUP" --actor_freeze_updates 50 --run_name "$N" --logger tensorboard --headless > "/d/inter iit/collab/runs/$N.log" 2>&1
echo "[$N] train exit $? $(date +%H:%M)"
J=$(last_ckpt "$N"); echo "[$N] final $J"
bash "/d/inter iit/collab/tools/quick_speed.sh" "$J" "/d/inter iit/collab/speed/$N" 2>&1 | grep -v "^$"
[ -f "/d/inter iit/collab/runs/STOP_$TAG" ] && { echo "[$TAG] stop file found, not continuing"; exit 0; }

N2="${TAG}_FastV70"
"$PY" -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV70 --device cuda:0 --num_envs 192 --max_iterations 300 --seed 42 --resume_from "${J%_jit.pt}.pt" --run_name "$N2" --logger tensorboard --headless > "/d/inter iit/collab/runs/$N2.log" 2>&1
echo "[$N2] train exit $? $(date +%H:%M)"
J=$(last_ckpt "$N2"); echo "[$N2] final $J"
bash "/d/inter iit/collab/tools/quick_speed.sh" "$J" "/d/inter iit/collab/speed/$N2" 2>&1 | grep -v "^$"
echo "SOUP_CHAIN_DONE $(date +%H:%M)"
