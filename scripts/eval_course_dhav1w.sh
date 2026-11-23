#!/usr/bin/env bash
# Run a DHAV-1W policy over the CONTINUOUS obstacle course and write the
# per-section tables and figures.
#
#   scripts/eval_course_dhav1w.sh <checkpoint.pt>
#   VIEWER=1 scripts/eval_course_dhav1w.sh <checkpoint.pt>     # watch it live
#   VIDEO=1  scripts/eval_course_dhav1w.sh <checkpoint.pt>     # mp4 per speed (headless OK)
#   HARD=1   scripts/eval_course_dhav1w.sh <checkpoint.pt>     # taller obstacles
#   NOISE=1  scripts/eval_course_dhav1w.sh <checkpoint.pt>     # training-level sensor noise
#   NOISE=1 NOISE_SEED=3 ...                                   # another bias / noise draw
#   SPEEDS="1.0 2.0" scripts/eval_course_dhav1w.sh <checkpoint.pt>
#   scripts/eval_course_dhav1w.sh <ckpt> --turn curve --push-force 200   # extra args pass through
#
# One course, laid end to end, driven from a standing start once per speed:
#   start -> uneven -> random blocks -> stairs up -> deck + drop -> hurdles
#         -> lateral push -> walled corridor with a 90 deg left turn -> finish
# Commands come from a pure-pursuit "operator" that follows the course centre
# line (forward at the test speed + a yaw-rate command); the policy stays blind.
# Companion to eval_hs_dhav1w.sh, which runs each terrain as its own scene.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <checkpoint.pt> [extra eval_course args...]" >&2
  exit 2
fi
CKPT="$1"; shift
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }

# Override with PY=... if your interpreter is not on PATH.
PY="${PY:-python}"
RUN="$(basename "$(dirname "$CKPT")")"
STEM="$(basename "${CKPT%.*}")"
SUFFIX=""
EXTRA=()
if [[ -n "${HARD:-}" ]]; then
  EXTRA+=(--hard)
  SUFFIX="_hard"
fi
# Training-level sensor model: encoder bias +-0.015 rad per run plus per-step
# obs noise at the deploy.yaml levels. Written to its own folder so it never
# overwrites the noise-free result.
if [[ -n "${NOISE:-}" ]]; then
  EXTRA+=(--encoder-bias 0.015 --obs-noise 1 --noise-seed "${NOISE_SEED:-0}")
  SUFFIX="${SUFFIX}_noise${NOISE_SEED:-0}"
fi
OUT="${OUT:-$REPO/analysis/hs_dhav1w_course/$RUN/$STEM$SUFFIX}"
read -r -a SPEED_ARR <<< "${SPEEDS:-0.5 1.0 1.5 2.0}"

if [[ -n "${VIEWER:-}" ]]; then
  EXTRA+=(--viewer)
  # Same Wayland workaround as eval_hs_dhav1w.sh.
  export PYGLFW_LIBRARY_VARIANT=x11
  unset WAYLAND_DISPLAY
fi
if [[ -n "${VIDEO:-}" ]]; then
  EXTRA+=(--video-out "$OUT/videos")
fi

echo "[course] policy : $CKPT"
echo "[course] speeds : ${SPEED_ARR[*]} m/s"
echo "[course] out    : $OUT"

"$PY" scripts/eval_course_dhav1w.py \
  --policy "$CKPT" \
  --speeds "${SPEED_ARR[@]}" \
  --out "$OUT" \
  "${EXTRA[@]}" "$@"

echo
echo "[course] figures:"
find "$OUT" -name "*.png" | sort | sed 's/^/  /'
echo "[course] tables : $OUT/course_runs.csv, $OUT/course_segments.csv"
