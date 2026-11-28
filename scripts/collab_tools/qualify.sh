#!/usr/bin/env bash
set -euo pipefail

TOOLS=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY="$TOOLS/../../high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 MPLBACKEND=Agg
unset MUJOCO_GL
exec "$PY" "$TOOLS/qualify.py" "$@"
