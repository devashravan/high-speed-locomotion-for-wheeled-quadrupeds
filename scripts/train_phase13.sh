#!/usr/bin/env bash
# Phase13: speed on the competition's terrain, warm-started from p8_4400_mirror (docs/phase13.md).
# Mostly flat + the sweep's 4-10 cm uneven / bars / blocks / steps / rubble (no slopes or stairs),
# evaluator wheel contact (condim 6, rolling resistance), loosened speed exam, signed leg stroke,
# motor / joint-limit / flight / self-collision thresholds, action noise inside its caps.
# Run inside tmux, venv active.
#
#   bash scripts/train_phase13.sh                                   # 4096 envs, 5000 iterations
#   RESUME=/abs/logs/.../model_N.pt bash scripts/train_phase13.sh   # continue a Phase13 run
#
# Knobs: xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase13_tasks.py (XT13_*).
# Logs: logs/him_rsl_rl/mjlab/dhav1w/phase13/<date>_<RUN>/
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-5000}"
RUN="${RUN:-p13}"
DEVICE="${DEVICE:-cuda:0}"
WARM="${WARM:-runs/p8_4400_mirror/model_4400_mirror.pt}"
RESUME="${RESUME:-}"
export XT13_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p13] checks"
python scripts/test_phase13.py --device "$DEVICE" --num_envs 64 | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p13] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p13] resuming $RESUME"
else
  [ -f "$WARM" ] || { echo "[p13] no warm-start checkpoint: $WARM" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p13] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase13 \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p13] done"
