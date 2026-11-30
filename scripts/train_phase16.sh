#!/usr/bin/env bash
# Phase16: speed above 6 m/s with the deployability gate kept; warm-started from p15_1000
# (docs/phase16.md). Leg drive from 3.3 m/s, front wheels averaged over the stride (a push may
# end behind the hip if the wheel landed ahead of it), sprint-first terrain mix, leg std floor,
# 6000 iterations. Nothing above 10 cm, payload <= 20 kg (mostly on rough tiles).
# Run inside tmux, venv active.
#
#   bash scripts/train_phase16.sh                                   # 4096 envs, 6000 iterations
#   WARM=/abs/path/model_1000.pt bash scripts/train_phase16.sh      # another warm start
#   RESUME=/abs/logs/.../model_N.pt bash scripts/train_phase16.sh   # continue a Phase16 run
#
# Knobs: xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase16_tasks.py (XT16_*).
# Logs: logs/him_rsl_rl/mjlab/dhav1w/phase16/<date>_<RUN>/
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-6000}"
RUN="${RUN:-p16}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
if [ -z "${WARM:-}" ]; then
  # p15_1000: the repo copy if present, else the newest Phase15 run's model_1000.pt
  WARM="runs/p15_1000/model_1000.pt"
  if [ ! -f "$WARM" ]; then
    WARM="$(ls -d logs/him_rsl_rl/mjlab/dhav1w/phase15/*_p15 2>/dev/null | sort | tail -1)/model_1000.pt"
  fi
fi
export XT16_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p16] checks (warm start $WARM)"
python scripts/test_phase16.py --device "$DEVICE" --num_envs 64 --warm "$WARM" | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p16] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p16] resuming $RESUME"
else
  [ -f "$WARM" ] || { echo "[p16] no warm-start checkpoint: $WARM (set WARM=...)" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p16] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16 \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p16] done"
