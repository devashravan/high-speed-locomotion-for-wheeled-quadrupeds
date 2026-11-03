#!/usr/bin/env bash
# Train the DHAV-1W ablation models one after another, unattended.
#
#   scripts/train_ablation_dhav1w.sh                 # background, all three
#   FOREGROUND=1 scripts/train_ablation_dhav1w.sh    # watch it
#   SMOKE=1 FOREGROUND=1 scripts/train_ablation_dhav1w.sh   # 20 iters each: boot check
#   MODELS="3 4" MAX_ITER=5000 scripts/train_ablation_dhav1w.sh
#
# Models (model 1 = the existing Phase1 baseline checkpoint, not trained here):
#   2  old architecture (MLP) + tracking speed curriculum
#        xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1-SpeedCurr
#   3  VPIES               + tracking speed curriculum
#        xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr
#   4  VPIES               + original terrain-keyed speed curriculum
#        xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES
#
# Runs are sequential (one GPU). A failed run is recorded and the next one
# still starts. Checkpoints land every 100 iterations in
#   logs/him_rsl_rl/mjlab/dhav1w/$BUCKET/<date>_<run>/model_<N>.pt
# (VPIES runs also write model_<N>_jit.pt, which is what eval loads). When all
# runs finish, SUMMARY_<stamp>.txt next to them lists the final checkpoints and
# the eval command for each.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

PY="${PY:-python}"
DEVICE="${DEVICE:-cuda:0}"
# Same fleet size for every model so the comparison is fair. 1024 leaves
# headroom for VPIES's 50-frame history on the 6 GB laptop GPU.
NUM_ENVS="${NUM_ENVS:-1024}"
MAX_ITER="${MAX_ITER:-3000}"
SEED="${SEED:-42}"
MODELS="${MODELS:-2 3 4}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
BUCKET="${BUCKET:-ablation_$STAMP}"
if [[ -n "${SMOKE:-}" ]]; then
  MAX_ITER=20
  BUCKET="smoke_$STAMP"
fi
ROOT="$REPO/logs/him_rsl_rl/mjlab/dhav1w/$BUCKET"
mkdir -p "$ROOT"
MASTER="$ROOT/ablation.stdout.log"

if [[ -z "${FOREGROUND:-}" && -z "${_ABLATION_CHILD:-}" ]]; then
  # Detach the whole sequence so it survives the shell closing.
  _ABLATION_CHILD=1 STAMP="$STAMP" BUCKET="$BUCKET" MAX_ITER="$MAX_ITER" \
    nohup setsid bash "$0" "$@" >"$MASTER" 2>&1 &
  echo "[ablation] pid      : $!"
  echo "[ablation] runs dir : $ROOT"
  echo "[ablation] follow   : tail -f $MASTER"
  echo "[ablation] board    : tensorboard --logdir $ROOT"
  exit 0
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# train.py routes every run of this sequence into one bucket directory.
export XTERRA_LOG_BUCKET="$BUCKET"

task_for() {
  case "$1" in
    2) echo "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1-SpeedCurr" ;;
    3) echo "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr" ;;
    4) echo "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES" ;;
    *) return 1 ;;
  esac
}
name_for() {
  case "$1" in
    2) echo "m2_mlp_speedcurr" ;;
    3) echo "m3_vpies_speedcurr" ;;
    4) echo "m4_vpies_terraincurr" ;;
  esac
}

echo "[ablation] models   : $MODELS"
echo "[ablation] envs     : $NUM_ENVS on $DEVICE, $MAX_ITER iterations each, seed $SEED"
echo "[ablation] runs dir : $ROOT"

# CPU unit tests first: a broken curriculum should not burn GPU hours.
if "$PY" -c "import pytest" 2>/dev/null; then
  echo "[ablation] unit tests ..."
  if ! "$PY" -m pytest tests/test_speed_curriculum.py tests/test_vpies.py tests/test_obs_guard.py -q -p no:cacheprovider; then
    echo "[ablation] unit tests FAILED, nothing trained"
    exit 1
  fi
else
  echo "[ablation] pytest not installed, skipping unit tests"
fi

declare -A STATUS
for m in $MODELS; do
  task="$(task_for "$m")" || { echo "[ablation] unknown model '$m' (use 2, 3, 4)"; continue; }
  run="$(name_for "$m")"
  echo
  echo "[ablation] ===== model $m: $run ($task) started $(date '+%F %T') ====="
  t0=$(date +%s)
  "$PY" scripts/mjlab/train.py \
    --task "$task" \
    --num_envs "$NUM_ENVS" \
    --device "$DEVICE" \
    --max_iterations "$MAX_ITER" \
    --seed "$SEED" \
    --run_name "$run" \
    --logger tensorboard \
    --headless \
    "$@" 2>&1 | tee "$ROOT/${run}.stdout.log"
  rc=${PIPESTATUS[0]}
  mins=$(( ($(date +%s) - t0) / 60 ))
  if [[ $rc -eq 0 ]]; then STATUS[$m]="ok (${mins} min)"; else STATUS[$m]="FAILED rc=$rc (${mins} min)"; fi
  echo "[ablation] ===== model $m: ${STATUS[$m]} ====="
done

# ---- summary: final checkpoint + eval command per model ----
SUMMARY="$ROOT/SUMMARY_$STAMP.txt"
{
  echo "DHAV-1W ablation $STAMP  ($NUM_ENVS envs, $MAX_ITER iterations, seed $SEED)"
  echo "Model 1 (baseline) = your existing Phase1 checkpoint; evaluate it the same way."
  echo
  for m in $MODELS; do
    run="$(name_for "$m")" || continue
    dir="$(ls -d "$ROOT"/*_"$run" 2>/dev/null | tail -1)"
    echo "model $m  $run  [$( [[ -n "${STATUS[$m]:-}" ]] && echo "${STATUS[$m]}" || echo "not run" )]"
    echo "  task : $(task_for "$m")"
    if [[ -z "$dir" ]]; then echo "  no run dir"; echo; continue; fi
    echo "  dir  : $dir"
    if [[ "$m" == 2 ]]; then
      ckpt="$(ls "$dir"/model_*.pt 2>/dev/null | grep -v '_jit\.pt$' | sort -V | tail -1)"
    else
      ckpt="$(ls "$dir"/model_*_jit.pt 2>/dev/null | sort -V | tail -1)"
    fi
    if [[ -n "$ckpt" ]]; then
      echo "  final: $ckpt"
      echo "  eval : scripts/eval_hs_dhav1w.sh $ckpt"
    else
      echo "  no checkpoint found"
    fi
    echo
  done
  echo "Matched-iteration comparison with the 1040-iteration baseline: use model_1000"
  echo "(model_1000_jit.pt for VPIES) from each dir."
} | tee "$SUMMARY"
echo "[ablation] done $(date '+%F %T'). Summary: $SUMMARY"
