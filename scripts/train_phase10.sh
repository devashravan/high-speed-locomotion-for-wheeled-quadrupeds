#!/usr/bin/env bash
# Phase10: Phase8 model_4400 continued with a mirror-symmetric actor, member A's leg-propulsion
# rewards, a strict fall exam (raise < 1 %, lower > 2.5 %) and a flat-ground speed push.
# Run on mars, inside tmux, venv active.
#
#   bash scripts/train_phase10.sh                        # warm start: newest Phase8 run's model_4400.pt
#   WARM=/abs/model_N.pt bash scripts/train_phase10.sh   # other Phase8 / Phase10 checkpoint
#   ITERS=6000 RUN=p10_try2 bash scripts/train_phase10.sh
#
# Knobs: XT10_FALL_UP (0.01), XT10_FALL_DOWN (0.025), XT10_FALL_HARD (0.08), XT10_EXAM_EPISODES (120),
#        XT10_CAP_STEP (0.15), XT10_FLAT_MAX (7.0), XT10_FLAT_W (1.5), XT10_RETRACT_W (1.0),
#        XT10_BRAKE_W (3e-3), XT10_AIR_W (1.0), XT10_DASH (0.25), XT7_LR (1e-5).
# The speed grid and terrain levels of the warm-start checkpoint are carried over.
# Logs: logs/him_rsl_rl/mjlab/dhav1w/phase10/<date>_<RUN>/
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-4000}"
RUN="${RUN:-p10}"
DEVICE="${DEVICE:-cuda:0}"
ROOT="$PWD/logs/him_rsl_rl/mjlab/dhav1w"
default_warm() {
  local run
  run=$(ls -td "$ROOT"/phase8/*_p8* 2>/dev/null | head -1 || true)
  [ -n "$run" ] && [ -f "$run/model_4400.pt" ] && echo "$run/model_4400.pt"
}
WARM="${WARM:-$(default_warm || true)}"
[ -n "$WARM" ] && [ -f "$WARM" ] || { echo "[p10] warm-start checkpoint not found: '${WARM}' (set WARM=/abs/model_4400.pt)" >&2; exit 1; }
export XT_CURRICULUM_FROM="${XT_CURRICULUM_FROM:-$WARM}"
export XT10_ITERS="$ITERS"

echo "[p10] checks"
python scripts/test_phase10.py --device "$DEVICE" --num_envs 64 --ckpt "$WARM" | tail -1

echo "[p10] warm start from $WARM (speed grid and terrain levels carried over)"
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase10 \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless --warm_start "$WARM"
echo "[p10] done"
