#!/usr/bin/env bash
# Phase16b: p16_1000 continued -- wheel speed under XTerra's 40 rad/s, legs used at every speed,
# a stepping yaw gait, nose level, hips straight; 5 m/s ceiling. See docs/phase16b.md.
#
#   bash scripts/train_phase16b.sh                      # 4096 envs, 3000 iterations, warm start p16_1000
#   ITERS=2000 NUM_ENVS=4096 bash scripts/train_phase16b.sh
#   RESUME=logs/.../model_1200.pt bash scripts/train_phase16b.sh
#   WARM=path/to/other.pt bash scripts/train_phase16b.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-3000}"
RUN="${RUN:-p16b}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
if [ -z "${WARM:-}" ]; then
  # p16_1000: the repo copy, else the bundled copy
  for c in runs/p16_1000/model_1000.pt warm/p16_1000_model_1000.pt; do
    if [ -f "$c" ]; then WARM="$c"; break; fi
  done
  WARM="${WARM:-runs/p16_1000/model_1000.pt}"
fi
export XT16B_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p16b] checks"
python scripts/test_phase16b.py | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p16b] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p16b] resuming $RESUME"
else
  [ -f "$WARM" ] || { echo "[p16b] no warm-start checkpoint: $WARM (set WARM=...)" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p16b] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16b \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p16b] done"
