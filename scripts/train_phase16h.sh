#!/usr/bin/env bash
# Phase16h: baseline B1 p1_2159 continued -- wheel cap 39.5, reverse, 3-5 m/s handover, launch wheel ramp,
# with a frozen copy of p1_2159 as the teacher anchor. See docs/phase16h.md.
#
#   bash scripts/train_phase16h.sh                       # 4096 envs, 3000 iterations, saved every 100
#   P1=path/to/p1_2159_c70 bash scripts/train_phase16h.sh   # folder with model_2159.pt + model_2159_jit.pt
#   RESUME=logs/.../model_300.pt bash scripts/train_phase16h.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-3000}"
RUN="${RUN:-p16h}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
P1="${P1:-../team_models/baseline_b1/p1_2159_c70}"
WARM="${WARM:-$P1/model_2159.pt}"
export XT16H_TEACHER="${XT16H_TEACHER:-$(realpath "$P1/model_2159_jit.pt" 2>/dev/null || echo "$P1/model_2159_jit.pt")}"
export XT16H_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi
[ -f "$XT16H_TEACHER" ] || { echo "[p16h] no teacher: $XT16H_TEACHER (set P1=.../p1_2159_c70)" >&2; exit 1; }

echo "[p16h] checks"
python scripts/test_phase16h.py "$P1" | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p16h] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p16h] resuming $RESUME (teacher $XT16H_TEACHER)"
else
  [ -f "$WARM" ] || { echo "[p16h] no warm-start checkpoint: $WARM (set P1=.../p1_2159_c70)" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p16h] warm start $WARM, teacher $XT16H_TEACHER: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16h \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p16h] done"
