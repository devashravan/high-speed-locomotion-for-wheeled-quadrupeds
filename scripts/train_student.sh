#!/usr/bin/env bash
# Stage 5c, step 3: distil the clock teacher into the 360 -> 16 student (sbatch).
#
#   cd ~/hsl && TEACHER=logs/him_rsl_rl/mjlab/highspeed/phase3/<run>_p3_s5c_teacher/model_<N>.pt \
#       XT_STUDENT_GAIT=bound,3.5,0.60 sbatch scripts/train_student.sh
#
# Task ...-Phase3-Student = the teacher env with the gait clock PINNED to the
# probe's pick (XT_STUDENT_GAIT="gait,freq_hz,swing_duty", from
# scripts/probe_teacher.py's starred row). The student is model_9799's actor
# (XTERRA_STUDENT_INIT), trained by MixedDistillation: the env is stepped with
# the teacher's action with probability beta (1 -> 0 over 300 updates) and the
# student's otherwise; the label is always the teacher's deterministic action;
# the student's velocity-estimator loss is added. The teacher's curriculum /
# terrain state is restored from TEACHER (per-env terrain levels only at the
# teacher run's env count, 4096).
#
# Watch on TensorBoard: Loss/behavior (should fall and stay low once beta hits
# 0), Loss/estimator, Metrics/twist/sprint_v_sum / sprint_cnt (the student's own
# speed, meaningful only once beta is small), Loss/beta, Metrics/gait_clock/
# phase_lock_sum / phase_lock_cnt. A --resume_from of a student checkpoint
# carries beta, optimizer and curriculum; TEACHER / STUDENT_INIT are then ignored.
# Checkpoints carry student_state_dict + teacher_state_dict; model_N_jit.pt is
# the deployable student (scripts/export_policy_jit.py also accepts them).
#SBATCH --job-name=p3_s5c_s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_%j.out
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-dhav}"
cd "${REPO:-$HOME/hsl}"

: "${TEACHER:?set TEACHER=<teacher model_N.pt>}"
STUDENT_INIT="${STUDENT_INIT:-runs/p3_s5b/model_9799.pt}"
export XT_STUDENT_GAIT="${XT_STUDENT_GAIT:-bound,3.5,0.60}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-1500}"
RUN_NAME="${RUN_NAME:-p3_s5c_student}"

[[ -f "$TEACHER" ]] || { echo "[student] missing teacher $TEACHER"; exit 1; }
[[ -f "$STUDENT_INIT" ]] || { echo "[student] missing student init $STUDENT_INIT"; exit 1; }

export PYTHONPATH="$PWD:${PYTHONPATH:-}" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1
export XTERRA_TEACHER_CKPT="$TEACHER" XTERRA_STUDENT_INIT="$STUDENT_INIT"

echo "[student] teacher: $TEACHER  init: $STUDENT_INIT  gait: $XT_STUDENT_GAIT  envs: $NUM_ENVS  iterations: $MAX_ITER  run: $RUN_NAME"
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Student \
    --num_envs "$NUM_ENVS" --device cuda:0 --max_iterations "$MAX_ITER" \
    --experiment_name mjlab/dhav1w/highspeed --run_name "$RUN_NAME" \
    --logger tensorboard --headless "$@"
