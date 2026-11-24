#!/usr/bin/env bash
# Queue the split-VPIES fine-tune runs (Phase 3) on ONE GPU, one after the
# other: the speed run first, the yaw run as soon as it ends. Each run is a
# warm start from the same donor (Deva's Phase 2 model_2999.pt) at lr 1e-4.
#
#   scripts/queue_deva_ft.sh [donor.pt]            # default ckpt/model_2999.pt
#   ITERS=800 NUM_ENVS=4096 DEVICE=cuda:0 RUNS="Speed Yaw" scripts/queue_deva_ft.sh
#
# RUNS lists the task suffixes in order: "" (the control E0), "Speed", "Yaw".
# Use "E0" for the control. The yaw run starts whatever the speed run's result
# (a crash mid-run included); the queue stops only if a warm start fails to
# load, because the next run would fail the same way. Runs go to
# logs/him_rsl_rl/mjlab/dhav1w/deva_ft/phase3/<TS>_<run>; console output to
# logs/queue_deva_ft/<TS>_<run>.out.
set -u
cd "$(dirname "$0")/.."

DONOR="${1:-ckpt/model_2999.pt}"
ITERS="${ITERS:-800}"
NUM_ENVS="${NUM_ENVS:-4096}"
DEVICE="${DEVICE:-cuda:0}"
LR="${LR:-1e-4}"
RUNS="${RUNS:-Speed Yaw}"
EXP="mjlab/dhav1w_deva_ft"
OUT_DIR="logs/queue_deva_ft"

[ -f "$DONOR" ] || { echo "[queue] donor not found: $DONOR" >&2; exit 1; }
mkdir -p "$OUT_DIR"
# This checkout's code, not an editable install from another one.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

echo "[queue] $(date '+%F %T') donor=$DONOR iters=$ITERS envs=$NUM_ENVS device=$DEVICE lr=$LR runs: $RUNS"
for run in $RUNS; do
  suffix="$run"; [ "$run" = "E0" ] && suffix=""
  name="$(echo "${run}" | tr '[:upper:]' '[:lower:]')"
  task="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesFt${suffix}-Dhav1w-Phase3"
  out="$OUT_DIR/$(date +%Y-%m-%d_%H-%M-%S)_${name}.out"
  echo "[queue] $(date '+%F %T') start $run: $task -> $out"
  python scripts/mjlab/train.py \
      --task "$task" \
      --experiment_name "$EXP" \
      --run_name "$name" \
      --warm_start "$DONOR" \
      --learning_rate "$LR" \
      --max_iterations "$ITERS" \
      --num_envs "$NUM_ENVS" \
      --device "$DEVICE" \
      --logger tensorboard > "$out" 2>&1
  rc=$?
  echo "[queue] $(date '+%F %T') end $run: exit $rc"
  if grep -q "\[ERROR\] --warm_start" "$out"; then
    echo "[queue] warm start failed to load in $run; stopping the queue (see $out)" >&2
    exit 1
  fi
done
echo "[queue] $(date '+%F %T') all runs done"
