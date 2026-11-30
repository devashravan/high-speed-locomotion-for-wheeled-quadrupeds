#!/usr/bin/env bash
# Phase14: stance, ride height and leg drive for speed, warm-started from p13_3500 (docs/phase14.md).
# Open stance while moving (axles >= 0.18 m off centre, support edge ahead of the CoM), ride height
# 0.44 -> 0.38 m with speed, stronger leg stroke, full-strength COT penalties, curb tiles, stacked
# payload resets, low action noise. Phase13 terrain, evaluator wheels and loose exam underneath.
# Run inside tmux, venv active.
#
#   bash scripts/train_phase14.sh                                   # 4096 envs, 2500 iterations
#   RESUME=/abs/logs/.../model_N.pt bash scripts/train_phase14.sh   # continue a Phase14 run
#
# Knobs: xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase14_tasks.py (XT14_*).
# Logs: logs/him_rsl_rl/mjlab/dhav1w/phase14/<date>_<RUN>/
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-2500}"
RUN="${RUN:-p14}"
DEVICE="${DEVICE:-cuda:0}"
WARM="${WARM:-runs/p13_3500/model_3500.pt}"
RESUME="${RESUME:-}"
export XT14_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p14] checks"
python scripts/test_phase14.py --device "$DEVICE" --num_envs 64 | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p14] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p14] resuming $RESUME"
else
  [ -f "$WARM" ] || { echo "[p14] no warm-start checkpoint: $WARM" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p14] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase14 \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p14] done"
