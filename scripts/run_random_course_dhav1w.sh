#!/usr/bin/env bash
# Run a DHAV-1W policy over the continuous obstacle course with RANDOM terrain
# (random uneven bumps + random blocks), one full course run per speed.
#
#   scripts/run_random_course_dhav1w.sh <checkpoint.pt>
#   SEED=7 SPEEDS="2.0 3.0" scripts/run_random_course_dhav1w.sh <checkpoint.pt>
#   VIEWER=1 PY=mjpython scripts/run_random_course_dhav1w.sh <checkpoint.pt>
#
# SEED picks the random layout of bumps and blocks (same seed = same course).
# Use a different SEED to test a different random terrain.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <checkpoint.pt>" >&2
  exit 2
fi
CKPT="$1"
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }

PY="${PY:-python}"            # use PY=mjpython when VIEWER=1 on macOS
SEED="${SEED:-0}"
SPEEDS="${SPEEDS:-1.0 2.0 3.0}"
RUN="$(basename "$(dirname "$CKPT")")"
STEM="$(basename "${CKPT%.*}")"
OUT="${OUT:-$REPO/analysis/random_course_dhav1w/$RUN/$STEM/seed_$SEED}"

EXTRA=()
if [[ -n "${VIEWER:-}" ]]; then
  EXTRA+=(--viewer)
fi

read -r -a SPEED_ARR <<< "$SPEEDS"

echo "[random-course] policy : $CKPT"
echo "[random-course] seed   : $SEED"
echo "[random-course] speeds : ${SPEED_ARR[*]} m/s"
echo "[random-course] out    : $OUT"

"$PY" scripts/eval_course_dhav1w.py \
  --policy "$CKPT" \
  --speeds "${SPEED_ARR[@]}" \
  --seed "$SEED" \
  --out "$OUT" \
  ${EXTRA[@]+"${EXTRA[@]}"}

echo "[random-course] tables : $OUT/course_runs.csv, $OUT/course_segments.csv"
