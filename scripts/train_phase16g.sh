#!/usr/bin/env bash
# Phase16g: p16f_500 continued -- stance lock at launch, sprint-reference stride from the legs, honest flat command.
# See docs/phase16g.md.
#
#   bash scripts/train_phase16g.sh                       # 4096 envs, 1200 iterations, warm start p16f_500
#   WARM=path/to/model_500.pt bash scripts/train_phase16g.sh
#   RESUME=logs/.../model_1200.pt bash scripts/train_phase16g.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-1200}"
RUN="${RUN:-p16g}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
if [ -z "${WARM:-}" ]; then
  # p16f_500: the newest Phase16f run's model_500.pt (the full checkpoint, not the _jit file)
  WARM="$(ls -t $(find logs -path '*phase16f*' -name 'model_500.pt' 2>/dev/null) 2>/dev/null | head -1 || true)"
  WARM="${WARM:-warm/p16f_500.pt}"
fi
export XT16G_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p16g] checks"
python scripts/test_phase16g.py | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p16g] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p16g] resuming $RESUME"
else
  [ -f "$WARM" ] || { echo "[p16g] no warm-start checkpoint: $WARM (set WARM=.../model_500.pt)" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p16g] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16g \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p16g] done"
