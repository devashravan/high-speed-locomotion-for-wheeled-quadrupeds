#!/usr/bin/env bash
# Phase12: high-speed policy trained FROM SCRATCH (docs/phase12.md). No warm start.
# Full difficulty range with rows opened as failures stay low, terrain types sampled by learning
# progress, per-terrain speed limits earned +0.25 m/s at a time (raise only below a 1.5 % fall-or-
# collision chance per 15 s run), self-collision ends the episode, CaT on tilt / tumbling / self-
# collision / leg contact, trot imitation then relaxation, clock to 6 Hz, motor torque-speed reserve.
# Run inside tmux, venv active.
#
#   bash scripts/train_phase12.sh                                  # 8192 envs, 12000 iterations
#   NUM_ENVS=16384 bash scripts/train_phase12.sh                   # if the GPU has the memory (RTX 5090: try it)
#   RESUME=/abs/logs/.../model_N.pt bash scripts/train_phase12.sh  # continue a Phase12 run (curriculum restored)
#
# Knobs: see xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase12_tasks.py (XT12_*).
# Logs: logs/him_rsl_rl/mjlab/dhav1w/phase12/<date>_<RUN>/
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-8192}"
ITERS="${ITERS:-12000}"
RUN="${RUN:-p12}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
export XT12_ITERS="$ITERS"
unset XTERRA_WARM_START XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p12] checks"
python scripts/test_phase12.py --device "$DEVICE" --num_envs 64 | tail -1

EXTRA=()
if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p12] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p12] resuming $RESUME"
else
  echo "[p12] from scratch: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase12 \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless ${EXTRA[@]+"${EXTRA[@]}"}
echo "[p12] done"
