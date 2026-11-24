#!/usr/bin/env bash
# Train stages 1-5 of the report's plan one after another, each resuming model_4400 of the
# AbsCapsSettle run for 2500 iterations (MOE_IMPLEMENTATION_REPORT.md, M.21-M.22).
#
#   scripts/mjlab/queue_stages.sh                 # all five, in order
#   scripts/mjlab/queue_stages.sh clear success   # only these (names below)
#   DRY_RUN=1 scripts/mjlab/queue_stages.sh       # print the commands
#   ITERS=20 NUM_ENVS=256 scripts/mjlab/queue_stages.sh wheel_mean   # smoke run
#   DEVICE=cuda:3 scripts/mjlab/queue_stages.sh   # GPU (default cuda:0)
#
# Stage        task suffix (after ...Tile40PrivLat12AbsCaps)  change on top of AbsCapsSettle
#   wheel_mean  WheelMean   penalty on the raw wheel actor mean beyond +-9 (warm-up 100 updates)
#   clear       Clear       self-collision termination (judge: any self-contact fails)
#   success     Success     collision-aware terrain / fleet cap exams, fleet cap raise ceiling 6.5 m/s
#   robust      Robust      stacked disturbances twice as frequent + per-axis standstill penalty
#   all         All         clear + success + robust with the WheelMean algorithm
#   ceil        Ceil        (not in the default order) only the per-terrain cap ceilings +0.5: the base of clear / success /
#                           robust / all, so ceil alone isolates what the higher ceilings give
#
# Every stage starts from the same checkpoint, so each one is compared with the others (and with the
# model_4400 baseline) on its own: run the 114-case sweep on the stage's checkpoints afterwards.
# Resume (not warm start): weights, optimizer, std schedule, curricula and terrain levels carry over.
# --learning_rate 1e-5 starts the adaptive learning rate low; it adapts from there (the std-schedule
# shadow bug that froze it is fixed, see tests/test_std_schedule.py).
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

PY="${PY:-python}"
LOAD_RUN="${LOAD_RUN:-2026-11-24_19-11-42_tile40_lat12_abscaps_settle}"
CKPT="${CKPT:-model_4400.pt}"
ITERS="${ITERS:-2500}"
DEVICE="${DEVICE:-cuda:0}"
EXP="mjlab/dhav1w_moe_speed_unlock_scratch"
BASE="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCaps"
TAIL="H12BlendXml-Dhav1w-Phase1"

declare -A TASK=( [wheel_mean]=WheelMean [ceil]=Ceil [clear]=Clear [success]=Success [robust]=Robust [all]=All )
ORDER=(wheel_mean clear success robust all)  # 'ceil' is run only when named
STAGES=("$@"); [ ${#STAGES[@]} -eq 0 ] && STAGES=("${ORDER[@]}")

for s in "${STAGES[@]}"; do
  [ -n "${TASK[$s]:-}" ] || { echo "unknown stage '$s' (one of: ${ORDER[*]})" >&2; exit 2; }
  cmd=("$PY" scripts/mjlab/train.py --task "${BASE}${TASK[$s]}${TAIL}"
       --experiment_name "$EXP" --run_name "$s"
       --resume true --load_run "$LOAD_RUN" --checkpoint "$CKPT"
       --learning_rate 1e-5 --max_iterations "$ITERS" --logger tensorboard --device "$DEVICE")
  [ -n "${NUM_ENVS:-}" ] && cmd+=(--num_envs "$NUM_ENVS")
  echo "=== stage $s: ${cmd[*]}"
  [ -n "${DRY_RUN:-}" ] && continue
  "${cmd[@]}" || echo "!!! stage $s exited with $? (continuing with the next one)" >&2
done
