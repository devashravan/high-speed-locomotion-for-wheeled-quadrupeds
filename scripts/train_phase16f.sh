#!/usr/bin/env bash
# Phase16f: p16e_700 continued -- wheel cap 39.5, adaptive speed on rough tiles, launch posture.
# See docs/phase16f.md.
#
#   bash scripts/train_phase16f.sh                       # 4096 envs, 800 iterations, warm start p16e_700
#   WARM=path/to/model_700.pt bash scripts/train_phase16f.sh
#   RESUME=logs/.../model_1200.pt bash scripts/train_phase16f.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-800}"
RUN="${RUN:-p16f}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
if [ -z "${WARM:-}" ]; then
  # p16e_700: the newest Phase16e run's model_700.pt (the full checkpoint, not the _jit file)
  WARM="$(ls -t $(find logs -path '*phase16e*' -name 'model_700.pt' 2>/dev/null) 2>/dev/null | head -1 || true)"
  WARM="${WARM:-warm/p16e_700.pt}"
fi
export XT16F_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p16f] checks"
python scripts/test_phase16f.py | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p16f] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p16f] resuming $RESUME"
else
  [ -f "$WARM" ] || { echo "[p16f] no warm-start checkpoint: $WARM (set WARM=.../model_700.pt)" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p16f] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16f \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p16f] done"
