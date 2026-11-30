#!/usr/bin/env bash
# Phase11: speed stage from p8_4400_mirror (docs/phase11.md).
# One medium difficulty per terrain, one speed limit per terrain judged on the fall probability of a
# 15 s run at the limit, running starts, commands near the current speed, clock to 5.2 Hz with the trot
# reference faded out above 5.5-7 m/s, leg-drive rewards, two-stage penalties, wider leg exploration.
# Run inside tmux, venv active.
#
#   bash scripts/train_phase11.sh                         # warm start: runs/p8_4400_mirror/model_4400_mirror.pt
#   WARM=/abs/model_N.pt bash scripts/train_phase11.sh    # another Phase8/10/11 checkpoint
#   ITERS=6000 RUN=p11_try2 bash scripts/train_phase11.sh
# 4096 envs: 8192 did not fit on mars (RTX 4070 SUPER, 12 GB).
#
# Knobs: XT11_FALL_UP (0.02), XT11_FALL_DOWN (0.05), XT11_FALL_HARD (0.12), XT11_STEP (0.25), XT11_EXAM_S (4000),
#        XT11_RUN_START (0.25), XT11_NEAR (0.25), XT11_STICK_MAX (9.0), XT11_F_MAX (5.2), XT11_IMIT_OFF0/1 (5.5/7.0),
#        XT11_RETRACT_MAX (4.5), XT11_PROTRACT_W (0.5), XT11_SPRINT_W (1.5), XT11_STAGE_A (2000), XT11_STAGE_RAMP (1500),
#        XT11_STD_LEG (0.8), XT11_STD_WHEEL (0.4), XT11_STD_LEG_INIT (0.45), XT11_ENTROPY (0.004), XT11_LR (1e-4).
# Speed limits: read from the warm-start checkpoint (a Phase11 grid as is, a Phase6-10 grid at medium difficulty).
# Logs: logs/him_rsl_rl/mjlab/dhav1w/phase11/<date>_<RUN>/
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-5000}"
RUN="${RUN:-p11}"
DEVICE="${DEVICE:-cuda:0}"
WARM="${WARM:-$PWD/runs/p8_4400_mirror/model_4400_mirror.pt}"
[ -f "$WARM" ] || { echo "[p11] warm-start checkpoint not found: '${WARM}' (set WARM=/abs/model_N.pt)" >&2; exit 1; }
export XT_CURRICULUM_FROM="${XT_CURRICULUM_FROM:-$WARM}"
export XT11_ITERS="$ITERS"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p11] checks"
python scripts/test_phase11.py --device "$DEVICE" --num_envs 64 --ckpt "$WARM" | tail -1

echo "[p11] warm start from $WARM, $NUM_ENVS envs, $ITERS iterations"
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase11 \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless --warm_start "$WARM"
echo "[p11] done"
