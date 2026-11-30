#!/usr/bin/env bash
# Phase8: imitation-relaxation gait + terrain-local speed target + straight-line hold
# (adaptive PPO, no teacher). Run on mars, inside tmux, venv active.
#
#   bash scripts/train_phase8.sh                       # warm start: P5 student (submitted model), else P6b, else newest P7b
#   WARM=/abs/model_N.pt bash scripts/train_phase8.sh  # other donor (Phase4-6 student, Phase7, Phase7b, Phase8)
#   WARM=none bash scripts/train_phase8.sh             # from scratch
#   ITERS=6000 RUN=p8_try2 XT8_GAIT=bound bash scripts/train_phase8.sh
#
# Knobs: XT8_GAIT (trot), XT8_IMIT_W (3.0), XT8_RELAX_W (0.75), XT8_IMIT_ITERS (1000),
#        XT8_RELAX_ITERS (1500), XT8_STRAIGHT (0.30), XT8_STRAIGHT_W (2.0), XT8_STICK_MAX (6.5),
#        XT8_SEED_BASE (3.6), XT7_LR (1e-5), XT7_CAT_MAX (0.5), XT7_SWEEP (0.12).
# Logs: logs/him_rsl_rl/mjlab/dhav1w/phase8/<date>_<RUN>/
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-8000}"
RUN="${RUN:-p8}"
DEVICE="${DEVICE:-cuda:0}"
ROOT="$PWD/logs/him_rsl_rl/mjlab/dhav1w"
last_ckpt() {  # highest model_N.pt of the newest run folder matching $1
  local run
  run=$(ls -td $1 2>/dev/null | head -1 || true)
  [ -n "$run" ] && ls "$run"/model_*.pt 2>/dev/null | grep -v '_jit\.pt$' | sort -V | tail -1
}
default_warm() {
  local f
  for f in "$ROOT"/highspeed/*_p5_student_ft/model_3999.pt; do [ -f "$f" ] && { echo "$f"; return; }; done
  for pat in "$ROOT/highspeed/*_p5_student_ft" "$ROOT/highspeed/*_p6b_student_ft" "$ROOT/phase7b/*_p7b*"; do
    f=$(last_ckpt "$pat" || true)
    [ -n "$f" ] && { echo "$f"; return; }
  done
}
WARM="${WARM:-$(default_warm)}"
WARM="${WARM:-none}"
# Phase8 seeds its own speed grid and terrain levels (13 terrain columns).
export XT_CURRICULUM_FROM="${XT_CURRICULUM_FROM:-none}"
export XT8_ITERS="$ITERS"

echo "[p8] checks"
python scripts/test_phase8.py --device "$DEVICE" --num_envs 64 | tail -1

ARGS=(--task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase8 --num_envs "$NUM_ENVS" --device "$DEVICE"
      --max_iterations "$ITERS" --logger tensorboard --run_name "$RUN" --headless)
if [ "$WARM" != "none" ]; then
  [ -f "$WARM" ] || { echo "[p8] warm-start checkpoint not found: $WARM (set WARM=... or WARM=none)" >&2; exit 1; }
  echo "[p8] warm start from $WARM"
  ARGS+=(--warm_start "$WARM")
else
  echo "[p8] from scratch"
fi
PYTHONUTF8=1 python scripts/mjlab/train.py "${ARGS[@]}"
echo "[p8] done"
