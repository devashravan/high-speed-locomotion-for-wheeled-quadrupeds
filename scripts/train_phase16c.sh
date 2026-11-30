#!/usr/bin/env bash
# Phase16c: p16b_2700 continued -- walk with the legs at low speed, roll only to gain speed,
# 6.5 m/s ceiling on every terrain. See docs/phase16c.md.
#
#   bash scripts/train_phase16c.sh                       # 4096 envs, 3000 iterations, warm start p16b_2700
#   WARM=path/to/model_2700.pt bash scripts/train_phase16c.sh
#   RESUME=logs/.../model_1200.pt bash scripts/train_phase16c.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-3000}"
RUN="${RUN:-p16c}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
if [ -z "${WARM:-}" ]; then
  # p16b_2700: the newest Phase16b run's model_2700.pt (the full checkpoint, not the _jit file)
  WARM="$(ls -t $(find logs -path '*phase16b*' -name 'model_2700.pt' 2>/dev/null) 2>/dev/null | head -1 || true)"
  WARM="${WARM:-warm/p16b_2700.pt}"
fi
export XT16C_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p16c] checks"
python scripts/test_phase16c.py | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p16c] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p16c] resuming $RESUME"
else
  [ -f "$WARM" ] || { echo "[p16c] no warm-start checkpoint: $WARM (set WARM=.../model_2700.pt)" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p16c] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16c \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p16c] done"
