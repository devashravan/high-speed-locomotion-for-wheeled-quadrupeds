#!/usr/bin/env bash
# Phase16e: p16d_1600 continued -- blocks at speed, 11 cm swing lift on rough tiles, leg speed reserve.
# See docs/phase16e.md.
#
#   bash scripts/train_phase16e.sh                       # 4096 envs, 1000 iterations, warm start p16d_1600
#   WARM=path/to/model_1600.pt bash scripts/train_phase16e.sh
#   RESUME=logs/.../model_1200.pt bash scripts/train_phase16e.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-1000}"
RUN="${RUN:-p16e}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
if [ -z "${WARM:-}" ]; then
  # p16d_1600: the newest Phase16d run's model_1600.pt (the full checkpoint, not the _jit file)
  WARM="$(ls -t $(find logs -path '*phase16d*' -name 'model_1600.pt' 2>/dev/null) 2>/dev/null | head -1 || true)"
  WARM="${WARM:-warm/p16d_1600.pt}"
fi
export XT16E_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p16e] checks"
python scripts/test_phase16e.py | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p16e] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p16e] resuming $RESUME"
else
  [ -f "$WARM" ] || { echo "[p16e] no warm-start checkpoint: $WARM (set WARM=.../model_1600.pt)" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p16e] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16e \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p16e] done"
