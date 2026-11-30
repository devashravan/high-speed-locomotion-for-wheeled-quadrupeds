#!/usr/bin/env bash
# Phase7: single-stage adaptive PPO + CaT (no teacher). Run on mars, inside tmux, venv active.
#
#   bash scripts/train_phase7.sh                       # warm start from the P6b student (default)
#   WARM=/abs/model_N.pt bash scripts/train_phase7.sh  # other donor (any Phase4-6 student / Phase7 run)
#   WARM=none bash scripts/train_phase7.sh             # from scratch (slower: no gait to start from)
#   NUM_ENVS=2048 ITERS=6000 RUN=p7_try2 bash scripts/train_phase7.sh
#
# Knobs (env vars, read at task registration): XT7_FULLSTICK (0.30), XT7_SWEEP (0.12),
# XT7_CAT_MAX (0.5), XT_SYMMETRY (1). Logs: logs/him_rsl_rl/mjlab/dhav1w/phase7/<date>_<RUN>/
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-10000}"
RUN="${RUN:-p7}"
DEVICE="${DEVICE:-cuda:0}"
LOGS="$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed"
default_warm() {  # the P6b fine-tune checkpoint we uploaded (model_3600), else the newest P6b fine-tune checkpoint
  local f run
  for f in "$LOGS/p6b_student_ft/4.56m:s/model_3600.pt" "$LOGS"/*_p6b_student_ft/model_3600.pt; do
    [ -f "$f" ] && { echo "$f"; return; }
  done
  run=$(ls -td "$LOGS"/*_p6b_student_ft 2>/dev/null | head -1 || true)
  [ -n "$run" ] && ls "$run"/model_*.pt 2>/dev/null | grep -v '_jit\.pt$' | sort -V | tail -1
}
WARM="${WARM:-$(default_warm)}"
WARM="${WARM:-none}"

echo "[p7] checks"
python scripts/test_phase7.py --device "$DEVICE" --num_envs 64 | tail -1

ARGS=(--task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7 --num_envs "$NUM_ENVS" --device "$DEVICE"
      --max_iterations "$ITERS" --logger tensorboard --run_name "$RUN" --headless)
if [ "$WARM" != "none" ]; then
  [ -f "$WARM" ] || { echo "[p7] warm-start checkpoint not found: $WARM (set WARM=... or WARM=none)" >&2; exit 1; }
  echo "[p7] warm start from $WARM"
  ARGS+=(--warm_start "$WARM")
else
  echo "[p7] from scratch"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py "${ARGS[@]}"
echo "[p7] done"
