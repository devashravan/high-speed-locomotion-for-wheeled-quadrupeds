#!/usr/bin/env bash
# Stage 5d: distil the TG teacher into the blind 360 -> 16 student on the cluster (sbatch).
#
#   cd ~/hsl && git pull origin tg-teacher-wip \
#     && TEACHER=runs/p3_s5d_tg_teacher/model_4999.pt sbatch scripts/train_tg_student.sh && squeue -u $USER
#   TEACHER=... XT_STUDENT_GAIT=trot,2.5,0.65,0.05 sbatch scripts/train_tg_student.sh   # another picked cell
#   tail -f ~/hsl/slurm_*.out
#
# Task ...-Phase3-TG-Student = the stage-5 env (stock 8 Pos_*/Vel_* terms, 360-d actor) with the gait clock
# fixed to XT_STUDENT_GAIT (the probe's pick) and a privileged `teacher` obs group. MixedDistillation: the
# env action is the label with probability beta (1 -> 0 over 300 updates), else the student's own; the
# regression target is always the label, routed per env by |vx_cmd| >= 3.5 m/s: the TG teacher
# (XTERRA_TEACHER_CKPT, decoded through GaitTGDecoder) above, model_9799 (XTERRA_LOW_TEACHER_CKPT) below.
# The student starts from STUDENT_INIT (model_9799), std reset to 0.1. MSE + estimator loss, lr 5e-4.
# Spec: docs/superpowers/specs/2026-11-07-tg-teacher-design.md section 8 ; CHANGES.md, stage 5d.
#
# Logs: logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_student/
#   (TensorBoard events, model_<N>.pt every 50 iterations, params/{agent,deploy,env}.yaml)
#
# Watch on TensorBoard (exact tags):
#   Loss/behavior   falls from ~0.1 (the TG-routed share dominates at first)
#   Loss/estimator  stays small (~0.005)
#   Loss/beta       1 -> 0 over the first 300 iterations
#   Loss/tg_label_frac   share of labels from the TG teacher (~0.2-0.3: command draws >= 3.5 m/s)
#   Metrics/twist/sprint_v_sum / sprint_cnt   achieved sprint speed of the student itself
#
# After training:
#   1. no probe; run the acceptance (student vs teacher on the pinned row, flat, 0 and 10 kg):
#        python scripts/student_gait_acceptance.py --student <run>/model_N.pt \
#            --teacher "$TEACHER" --gait "$XT_STUDENT_GAIT"
#   2. the unchanged battery (top_speed.py, 100 m dash, robust_probe, test_suite_dhav1w.py,
#      eval_obstacle_course.py, eval_course_dhav1w), 0 and 10 kg
#   3. only if 1 and 2 pass and the sim2sim top speed beats 4.6 m/s:
#        python scripts/export_policy_jit.py --submission <run>/model_N.pt
#SBATCH --job-name=p3_s5d_s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_%j.out
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-dhav}"
cd "${REPO:-$HOME/hsl}"

: "${TEACHER:?set TEACHER=<TG teacher model_N.pt> (e.g. TEACHER=runs/p3_s5d_tg_teacher/model_4999.pt)}"
export XT_STUDENT_GAIT="${XT_STUDENT_GAIT:-bound,2.5,0.65,0.05}"
LOW_TEACHER="${XTERRA_LOW_TEACHER_CKPT:-runs/p3_s5b/model_9799.pt}"
STUDENT_INIT="${STUDENT_INIT:-runs/p3_s5b/model_9799.pt}"
for f in "$TEACHER" "$LOW_TEACHER" "$STUDENT_INIT"; do
    [ -f "$f" ] || { echo "[tg-student] missing checkpoint: $f" >&2; exit 1; }
done
export XTERRA_TEACHER_CKPT="$TEACHER" XTERRA_LOW_TEACHER_CKPT="$LOW_TEACHER" XTERRA_STUDENT_INIT="$STUDENT_INIT"

NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-1500}"
RUN_NAME="${RUN_NAME:-p3_s5d_tg_student}"

export PYTHONPATH="$PWD:${PYTHONPATH:-}" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1

echo "[tg-student] gait: $XT_STUDENT_GAIT  teacher: $TEACHER  low: $LOW_TEACHER  init: $STUDENT_INIT"
echo "[tg-student] envs: $NUM_ENVS  iterations: $MAX_ITER  run: $RUN_NAME"
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Student \
    --num_envs "$NUM_ENVS" --device cuda:0 --max_iterations "$MAX_ITER" \
    --experiment_name mjlab/dhav1w/highspeed --run_name "$RUN_NAME" \
    --logger tensorboard --headless "$@"
