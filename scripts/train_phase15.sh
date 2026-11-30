#!/usr/bin/env bash
# Phase15: blocks, stance as a constraint, the sweep's payload, knee fold; warm-started from p14_1500
# (docs/phase15.md). Box-built scattered blocks (one-wheel hits) + wheel-impact penalty; stance
# width / front support as CaT constraints; 6-25 kg payload placed like the scenario sweep's;
# calves kept off their fold limit. Phase14 terrain, stance terms, curbs and noise caps underneath.
# Run inside tmux, venv active.
#
#   bash scripts/train_phase15.sh                                   # 4096 envs, 2000 iterations
#   RESUME=/abs/logs/.../model_N.pt bash scripts/train_phase15.sh   # continue a Phase15 run
#
# Knobs: xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase15_tasks.py (XT15_*).
# Logs: logs/him_rsl_rl/mjlab/dhav1w/phase15/<date>_<RUN>/
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-2000}"
RUN="${RUN:-p15}"
DEVICE="${DEVICE:-cuda:0}"
WARM="${WARM:-runs/p14_1500/model_1500.pt}"
RESUME="${RESUME:-}"
export XT15_ITERS="$ITERS"
unset XT_CURRICULUM_FROM XTERRA_TEACHER

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p15] checks"
python scripts/test_phase15.py --device "$DEVICE" --num_envs 64 | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p15] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p15] resuming $RESUME"
else
  [ -f "$WARM" ] || { echo "[p15] no warm-start checkpoint: $WARM" >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p15] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase15 \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p15] done"
