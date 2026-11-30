#!/usr/bin/env bash
# Phase7b: Phase7 + gait clock / bound prior, narrow CaT, heading training, leg-speed exam.
# Run on mars, inside tmux, venv active.
#
#   bash scripts/train_phase7b.sh                       # warm start from the newest Phase7 checkpoint
#   WARM=/abs/model_N.pt bash scripts/train_phase7b.sh  # other donor (Phase7 / Phase4-6 student)
#   WARM=none bash scripts/train_phase7b.sh             # from scratch
#   ITERS=8000 RUN=p7b_try2 XT7B_GAIT_W=1.5 bash scripts/train_phase7b.sh
#
# Knobs: XT7B_GAIT_W (1.0), XT7B_FULLSTICK (0.15), XT7_SWEEP (0.12), XT7_CAT_MAX (0.5), XT7_LR (1e-5).
# Logs: logs/him_rsl_rl/mjlab/dhav1w/phase7b/<date>_<RUN>/
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-10000}"
RUN="${RUN:-p7b}"
DEVICE="${DEVICE:-cuda:0}"
P7="$PWD/logs/him_rsl_rl/mjlab/dhav1w/phase7"
default_warm() {  # highest model_N.pt of the newest Phase7 run
  local run
  run=$(ls -td "$P7"/*_p7* 2>/dev/null | head -1 || true)
  [ -n "$run" ] && ls "$run"/model_*.pt 2>/dev/null | grep -v '_jit\.pt$' | sort -V | tail -1
}
WARM="${WARM:-$(default_warm)}"
WARM="${WARM:-none}"

echo "[p7b] checks"
python scripts/test_phase7b.py --device "$DEVICE" --num_envs 64 | tail -1

ARGS=(--task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7b --num_envs "$NUM_ENVS" --device "$DEVICE"
      --max_iterations "$ITERS" --logger tensorboard --run_name "$RUN" --headless)
if [ "$WARM" != "none" ]; then
  [ -f "$WARM" ] || { echo "[p7b] warm-start checkpoint not found: $WARM" >&2; exit 1; }
  echo "[p7b] warm start from $WARM"
  ARGS+=(--warm_start "$WARM")
else
  echo "[p7b] from scratch"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py "${ARGS[@]}"
echo "[p7b] done"
