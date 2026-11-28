#!/usr/bin/env bash
# soup2_chain.sh <tag> <start .pt> : full resume of soup1 model_50 (critic fitted, actor = soup) into FastV65 with the
# actor starting at the 1e-5 LR floor (cold Adam after the freeze: lr 1e-4 gave KL 0.93 in one update), 250 updates;
# then FastV70 (mixed finish) 300 updates. Stops if a stage fails (Codex r18). quick_speed after each stage.
set -u
TAG="$1"; CK="$2"
cd "/d/inter iit/own-fast"; unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
final_ckpt() { local R; R="$PWD/$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_"$1" | tail -1)"; ls "$R"/model_*_jit.pt | sed 's/.*model_\([0-9]*\)_jit.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-; }
for ST in "FastV65 250" "FastV70 300"; do
  set -- $ST; T=$1; I=$2; N="${TAG}_$T"
  "$PY" -u scripts/mjlab/train.py --task "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-$T" --device cuda:0 --num_envs 192 --max_iterations "$I" --seed 42 --resume_from "$CK" --learning_rate 1e-5 --actor_freeze_updates 0 --run_name "$N" --logger tensorboard --headless > "/d/inter iit/collab/runs/$N.log" 2>&1
  RC=$?; echo "[$N] train exit $RC $(date +%H:%M)"
  [ $RC -ne 0 ] && { echo "[$N] FAILED, stopping"; exit 1; }
  J=$(final_ckpt "$N"); echo "[$N] final $J"; CK="${J%_jit.pt}.pt"
  bash "/d/inter iit/collab/tools/quick_speed.sh" "$J" "/d/inter iit/collab/speed/$N" 2>&1 | grep -v "^$"
  [ -f "/d/inter iit/collab/runs/STOP_$TAG" ] && { echo "[$TAG] stop file, not continuing"; exit 0; }
done
echo "SOUP2_DONE $(date +%H:%M)"
