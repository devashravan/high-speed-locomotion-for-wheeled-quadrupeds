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
# M.24 stages, resuming model_6800 of the Clear run (not in the default order; CLEAR_RUN must name that run's folder):
#   clear_gap   ClearGap    Clear with leg_pair_clearance_xz replaced by a barrier on the same-side wheel-cylinder gap
#   clear_cont  Clear       control: Clear itself resumed from the same checkpoint, to separate the barrier from more training
#
#   CLEAR_RUN=<TS>_clear DEVICE=cuda:1 scripts/mjlab/queue_stages.sh clear_gap clear_cont
#
# M.25 stages, also resuming model_6800 of the Clear run (CLEAR_RUN as above). All on the ClearStackWheel base:
# bars and potholes, the stacked-disturbance curriculum, wheel drive headroom (target <= 39, speed band 37-40 rad/s, no idle stance spin)
# and one-sided forward tracking.
#   csw              ClearStackWheel               the base alone (control for the three below)
#   csw_gap          ClearStackWheelGap            + wheel-pair and wheel-calf clearance barriers, x2 off the flat column
#   csw_speed        ClearStackWheelSpeed          + thigh-driven stride (front reach, swing braking work, rim match,
#                                                    stance wheel headroom) with the barriers as a guard
#   csw_both         ClearStackWheelGapSpeed       + both
#   csw_both_robust  ClearStackWheelGapSpeedRobust + Robust's denser payload and pushes (queued after the others)
#
#   parallel, one GPU each:
#     CLEAR_RUN=<TS>_clear DEVICE=cuda:0 scripts/mjlab/queue_stages.sh csw_gap   &
#     CLEAR_RUN=<TS>_clear DEVICE=cuda:1 scripts/mjlab/queue_stages.sh csw_speed &
#     CLEAR_RUN=<TS>_clear DEVICE=cuda:2 scripts/mjlab/queue_stages.sh csw_both  &
#   then queued:
#     CLEAR_RUN=<TS>_clear DEVICE=cuda:0 scripts/mjlab/queue_stages.sh csw csw_both_robust
#
# M.26 single-change stages: Clear + ONE M.25 change each, also from Clear model_6800 (CLEAR_RUN as above). Compare
# each with clear_cont (Clear itself from the same checkpoint); csw_both is the all-in stage.
#   only_wheel     ClearWheel         wheel drive headroom costs (target 39, band 37-40 rad/s, idle spin, torque)
#   only_stride    ClearStride        stride terms (front reach, swing braking work, rim match, stance headroom,
#                                     sprint smoothness), no clearance guard
#   only_barrier   ClearBarrier       wheel-pair + wheel-calf clearance barriers, x2 off the flat column
#   only_stack     ClearStack         stacked-disturbance curriculum on Clear's own columns (no bars)
#   only_terrain   ClearJudgeTerrain  potholes in uneven + the bars column
#   only_track     ClearTrack         one-sided forward tracking
#
#     CLEAR_RUN=<TS>_clear DEVICE=cuda:3 scripts/mjlab/queue_stages.sh clear_cont only_wheel only_stride only_barrier
#     CLEAR_RUN=<TS>_clear DEVICE=cuda:4 scripts/mjlab/queue_stages.sh only_stack only_terrain only_track
#
# M.27 drive posture (thigh sweeps the stride, stance knee kept extended at speed, stance wheel pushes, load shared
# evenly across the legs), also from Clear model_6800 (CLEAR_RUN as above):
#   only_drive     ClearDrive                    Clear + the four drive terms (compare with clear_cont)
#   csw_drive      ClearStackWheelGapSpeedDrive  csw_both + the four drive terms (compare with csw_both)
#
# M.31 sprint pay (split-VPIES A10 + HOUND), resuming csw_speed model_8800 (SPEED_RUN / SPEED_CKPT override the source):
#   csw_sprint     ClearStackWheelSpeedSprint    csw_speed + speed paid above 5 m/s (capped at the command), five effort
#                                                penalties halved from 4.5 to 5.5 m/s commanded, front thigh stop
#
#     DEVICE=cuda:1 scripts/mjlab/queue_stages.sh csw_sprint
#
# M.35 resuming csw_sprint model_10000 (SPRINT_RUN / SPRINT_CKPT override the source):
#   csw_sprint6    ClearStackWheelSpeedSprintSix csw_sprint + bars / pothole columns at the judge's heights + 20-25 %,
#                                                sprint lane from 5 m/s, motor_heat derating guard
#
#     DEVICE=cuda:1 scripts/mjlab/queue_stages.sh csw_sprint6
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

declare -A TASK=( [wheel_mean]=WheelMean [ceil]=Ceil [clear]=Clear [success]=Success [robust]=Robust [all]=All
                  [clear_gap]=ClearGap [clear_cont]=Clear
                  [csw]=ClearStackWheel [csw_gap]=ClearStackWheelGap [csw_speed]=ClearStackWheelSpeed
                  [csw_both]=ClearStackWheelGapSpeed [csw_both_robust]=ClearStackWheelGapSpeedRobust
                  [only_wheel]=ClearWheel [only_stride]=ClearStride [only_barrier]=ClearBarrier
                  [only_stack]=ClearStack [only_terrain]=ClearJudgeTerrain [only_track]=ClearTrack
                  [only_drive]=ClearDrive [csw_drive]=ClearStackWheelGapSpeedDrive
                  [csw_sprint]=ClearStackWheelSpeedSprint [csw_sprint6]=ClearStackWheelSpeedSprintSix )
CLEAR_CKPT="${CLEAR_CKPT:-model_6800.pt}"
declare -A SRC_RUN=() SRC_CKPT=()
for s in clear_gap clear_cont csw csw_gap csw_speed csw_both csw_both_robust \
         only_wheel only_stride only_barrier only_stack only_terrain only_track only_drive csw_drive; do
  SRC_RUN[$s]="${CLEAR_RUN:-}"; SRC_CKPT[$s]="$CLEAR_CKPT"
done
SRC_RUN[csw_sprint]="${SPEED_RUN:-2026-11-26_14-47-15_csw_speed}"; SRC_CKPT[csw_sprint]="${SPEED_CKPT:-model_8800.pt}"
SRC_RUN[csw_sprint6]="${SPRINT_RUN:-2026-11-27_03-21-33_csw_sprint}"; SRC_CKPT[csw_sprint6]="${SPRINT_CKPT:-model_10000.pt}"
ORDER=(wheel_mean clear success robust all)  # 'ceil' is run only when named
STAGES=("$@"); [ ${#STAGES[@]} -eq 0 ] && STAGES=("${ORDER[@]}")

for s in "${STAGES[@]}"; do
  [ -n "${TASK[$s]:-}" ] || { echo "unknown stage '$s' (one of: ${!TASK[*]})" >&2; exit 2; }
  run="$LOAD_RUN"; ckpt="$CKPT"
  if [ -n "${SRC_CKPT[$s]:-}" ]; then
    run="${SRC_RUN[$s]}"; ckpt="${SRC_CKPT[$s]}"
    [ -n "$run" ] || { echo "stage '$s' resumes the Clear run: set CLEAR_RUN=<its run folder>" >&2; exit 2; }
  fi
  cmd=("$PY" scripts/mjlab/train.py --task "${BASE}${TASK[$s]}${TAIL}"
       --experiment_name "$EXP" --run_name "$s"
       --resume true --load_run "$run" --checkpoint "$ckpt"
       --learning_rate 1e-5 --max_iterations "$ITERS" --logger tensorboard --device "$DEVICE")
  [ -n "${NUM_ENVS:-}" ] && cmd+=(--num_envs "$NUM_ENVS")
  echo "=== stage $s: ${cmd[*]}"
  [ -n "${DRY_RUN:-}" ] && continue
  "${cmd[@]}" || echo "!!! stage $s exited with $? (continuing with the next one)" >&2
done
