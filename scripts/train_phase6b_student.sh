#!/usr/bin/env bash
# Phase6b student pipeline (run on mars, inside tmux, venv active):
#   1. DAgger distillation from the P6 teacher   (4000 it, ceiling = teacher grid)
#   2. fine-tune of that student, PPO + teacher   (8000 it, no ceiling, up to 9 m/s)
#
#   bash scripts/train_phase6b_student.sh
#   TEACHER=/abs/model_N.pt bash scripts/train_phase6b_student.sh     # other teacher
#   SKIP_DISTILL=1 STUDENT=/abs/model_N.pt bash scripts/train_phase6b_student.sh   # fine-tune only
#   NUM_ENVS=2048 bash scripts/train_phase6b_student.sh
set -euo pipefail
cd "$(dirname "$0")/.."
LOGS="$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed"
NUM_ENVS="${NUM_ENVS:-4096}"

newest() {  # newest run folder *_<kind>, highest model_N.pt in it
  local run
  run=$(ls -td "$LOGS"/*_"$1" 2>/dev/null | head -1 || true)
  [ -n "$run" ] || { echo "[p6b] no run *_$1 in $LOGS" >&2; exit 1; }
  ls "$run"/model_*.pt | grep -v '_jit\.pt$' | sort -V | tail -1
}

TEACHER="${TEACHER:-$(newest p6_teacher)}"
echo "[p6b] teacher: $TEACHER"
python scripts/test_phase6.py > /dev/null
python scripts/test_phase6b.py | tail -1

if [ "${SKIP_DISTILL:-0}" != 1 ]; then
  echo "[p6b] 1/2 distillation"
  XTERRA_TEACHER="$TEACHER" PYTHONUTF8=1 python scripts/mjlab/train.py \
    --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Student \
    --num_envs "$NUM_ENVS" --device cuda:0 --logger tensorboard --run_name p6b_student --headless
fi

STUDENT="${STUDENT:-$(newest p6b_student)}"
echo "[p6b] 2/2 fine-tune from $STUDENT"
XTERRA_TEACHER="$TEACHER" PYTHONUTF8=1 python scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Student-Finetune \
  --num_envs "$NUM_ENVS" --device cuda:0 --logger tensorboard --run_name p6b_student_ft \
  --warm_start "$STUDENT" --headless
echo "[p6b] done"
