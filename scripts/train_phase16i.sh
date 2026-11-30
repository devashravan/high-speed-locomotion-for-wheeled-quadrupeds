#!/usr/bin/env bash
# Phase16i: p16h_1400 + legs at every speed and in turns, no stance lock at launch, quiet legs before
# the run, trunk parallel to the ground. See docs/phase16i.md.
#
#   bash scripts/train_phase16i.sh                         # 4096 envs, 1500 iterations, saved every 100
#   WARM=path/to/model_1400.pt bash scripts/train_phase16i.sh
#   RESUME=logs/.../model_300.pt bash scripts/train_phase16i.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-1500}"
RUN="${RUN:-p16i}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
if [ -z "${WARM:-}" ]; then
  WARM="$(find logs -path '*phase16h*' -name 'model_1400.pt' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
fi
export XT16I_ITERS="$ITERS"
export XT16H_TEACHER="${XT16I_TEACHER:-}"      # no anchor unless XT16I_TEACHER is set
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p16i] checks"
python scripts/test_phase16i.py | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p16i] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p16i] resuming $RESUME"
else
  [ -n "$WARM" ] && [ -f "$WARM" ] || { echo "[p16i] no warm-start checkpoint (p16h model_1400.pt); set WARM=..." >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p16i] warm start $WARM: $NUM_ENVS envs, $ITERS iterations, teacher '${XT16H_TEACHER:-none}'"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16i \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p16i] done"
