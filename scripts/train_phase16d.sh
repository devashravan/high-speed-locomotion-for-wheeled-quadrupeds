#!/usr/bin/env bash
# Phase16d: p16c_2200 continued -- backward, faster walking, posture (support under the COM), knees,
# 7 m/s ceiling on every terrain. See docs/phase16d.md.
#
#   bash scripts/train_phase16d.sh                       # 4096 envs, 2500 iterations, warm start p16c_2200
#   WARM=path/to/model_2200.pt bash scripts/train_phase16d.sh
#   RESUME=logs/.../model_1200.pt bash scripts/train_phase16d.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-2500}"
RUN="${RUN:-p16d}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
if [ -z "${WARM:-}" ]; then
  # p16c_2200: the newest Phase16c run's model_2200.pt (the full checkpoint, not the _jit file)
  WARM="$(ls -t $(find logs -path '*phase16c*' -name 'model_2200.pt' 2>/dev/null) 2>/dev/null | head -1 || true)"
  WARM="${WARM:-warm/p16c_2200.pt}"
fi
export XT16D_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p16d] checks"
python scripts/test_phase16d.py | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p16d] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p16d] resuming $RESUME"
else
  [ -f "$WARM" ] || { echo "[p16d] no warm-start checkpoint: $WARM (set WARM=.../model_2200.pt)" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p16d] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16d \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p16d] done"
