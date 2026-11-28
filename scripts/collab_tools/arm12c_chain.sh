#!/usr/bin/env bash
# Mars: full resume of the selected Arm 12 checkpoint into the launch-fix task.
set -eu

if [[ $# != 2 ]]; then
  echo "Usage: $0 <selected Arm 12 checkpoint> <launch-fix task ID>" >&2
  exit 2
fi

cd "$HOME/claude_stab"
checkpoint=$1
task=$2
case "$checkpoint" in
  logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm12/model_*.pt) ;;
  *) echo "Pass the selected training checkpoint from an _arm12 run." >&2; exit 2 ;;
esac
if [[ ! ${checkpoint##*/} =~ ^model_[0-9]+\.pt$ || ! -f $checkpoint ]]; then
  echo "Arm 12 training checkpoint is missing or invalid: $checkpoint" >&2
  exit 2
fi
if [[ -z $task || $task == xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm12 ]]; then
  echo "Pass the task ID for the forward-high launch fix." >&2
  exit 2
fi
if ! grep -qx 'arm12 exit 0' arm12.log 2>/dev/null; then
  echo "Wait for Arm 12 to finish successfully before launching its continuation." >&2
  exit 1
fi

export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
echo "resume $task from $checkpoint" > arm12c.log
status=0
"$HOME/venvs/dhav/bin/python" -u scripts/mjlab/train.py --task "$task" --device cuda:0 \
  --num_envs 4096 --num_steps_per_env 48 --max_iterations 500 --seed 42 --resume_from "$checkpoint" --run_name arm12c \
  --logger tensorboard --headless >> arm12c.log 2>&1 || status=$?
echo "arm12c exit $status" >> arm12c.log
exit "$status"
