#!/usr/bin/env bash
# Phase16j: p16i_1000 + p16i_100's high-speed legs (anchor on leg actions while running fast), p16i_1000
# kept below 3 m/s, level trunk before the run, higher / smoother yaw steps, flat cap 6.5 -> 7.0.
# See docs/phase16j.md.
#
#   WARM=.../phase16i/.../model_1000.pt TEACHER_HI=.../model_100_jit.pt TEACHER_LO=.../model_1000_jit.pt \
#     bash scripts/train_phase16j.sh
#   bash scripts/train_phase16j.sh      # DOD: everything from ~/inter_iit_mp1/p16i_run (P16I_DIR)
#   RESUME=logs/.../model_300.pt bash scripts/train_phase16j.sh
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_ENVS="${NUM_ENVS:-4096}"
ITERS="${ITERS:-2500}"
RUN="${RUN:-p16j}"
DEVICE="${DEVICE:-cuda:0}"
RESUME="${RESUME:-}"
# p16i checkpoints: P16I_DIR (DOD: ~/inter_iit_mp1/p16i_run with model_1000.pt + the jits), else logs/
P16I_DIR="${P16I_DIR:-$HOME/inter_iit_mp1/p16i_run}"
if [ -z "${WARM:-}" ]; then
  if [ -f "$P16I_DIR/model_1000.pt" ]; then WARM="$P16I_DIR/model_1000.pt"; else
  WARM="$(find logs -path '*phase16i*' -name 'model_1000.pt' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)"; fi
fi
_jit() { [ -f "$P16I_DIR/$1" ] && echo "$P16I_DIR/$1" || find logs -path '*phase16i*' -name "$1" 2>/dev/null | head -1 || true; }
export XT16J_ITERS="$ITERS"
export XT16J_TEACHER_HI="${TEACHER_HI:-${XT16J_TEACHER_HI:-$(_jit model_100_jit.pt)}}"
export XT16J_TEACHER_LO="${TEACHER_LO:-${XT16J_TEACHER_LO:-$(_jit model_1000_jit.pt)}}"
export XT16H_TEACHER=""
unset XT_CURRICULUM_FROM XTERRA_TEACHER
[ -n "$XT16J_TEACHER_HI" ] && [ -f "$XT16J_TEACHER_HI" ] || { echo "[p16j] TEACHER_HI (p16i_100 model_100_jit.pt) not found: '$XT16J_TEACHER_HI'" >&2; exit 1; }
[ -n "$XT16J_TEACHER_LO" ] && [ -f "$XT16J_TEACHER_LO" ] || { echo "[p16j] TEACHER_LO (p16i_1000 model_1000_jit.pt) not found: '$XT16J_TEACHER_LO'" >&2; exit 1; }

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || true
fi

echo "[p16j] checks"
python scripts/test_phase16j.py | tail -1

if [ -n "$RESUME" ]; then
  [ -f "$RESUME" ] || { echo "[p16j] no such checkpoint: $RESUME" >&2; exit 1; }
  EXTRA=(--resume_from "$RESUME")
  echo "[p16j] resuming $RESUME"
else
  [ -n "$WARM" ] && [ -f "$WARM" ] || { echo "[p16j] no warm-start checkpoint (p16i model_1000.pt); set WARM=..." >&2; exit 1; }
  EXTRA=(--warm_start "$WARM")
  echo "[p16j] warm start $WARM: $NUM_ENVS envs, $ITERS iterations"
fi
echo "[p16j] teachers: high-speed legs $XT16J_TEACHER_HI, low speed $XT16J_TEACHER_LO"
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16j \
  --num_envs "$NUM_ENVS" --device "$DEVICE" --max_iterations "$ITERS" --logger tensorboard \
  --run_name "$RUN" --headless "${EXTRA[@]}"
echo "[p16j] done"
