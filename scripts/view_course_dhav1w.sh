#!/usr/bin/env bash
# Open the MuJoCo viewer and watch a DHAV-1W policy drive the random obstacle
# course. The camera follows the robot base.
#
#   scripts/view_course_dhav1w.sh <checkpoint.pt>
#   SEED=7 SPEED=2.0 scripts/view_course_dhav1w.sh <checkpoint.pt>
#
# SEED picks the random bumps and blocks; SPEED is the forward command in m/s.
# Runs on macOS with mjpython (installed with mujoco). Use Ctrl+C to stop.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <checkpoint.pt>" >&2
  exit 2
fi
CKPT="$1"
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }

PY="${PY:-mjpython}"
SEED="${SEED:-0}"
SPEED="${SPEED:-1.0}"

echo "[viewer] policy : $CKPT"
echo "[viewer] seed   : $SEED   speed: $SPEED m/s"

VIEWER=1 PY="$PY" SEED="$SEED" SPEEDS="$SPEED" \
  "$REPO/scripts/run_random_course_dhav1w.sh" "$CKPT"
