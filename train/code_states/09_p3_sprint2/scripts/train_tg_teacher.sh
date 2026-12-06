#!/usr/bin/env bash
# Stage 5d: train the trajectory-generator (TG) TEACHER on the cluster (sbatch).
#
#   cd ~/hsl && git pull origin tg-teacher-wip && sbatch scripts/train_tg_teacher.sh && squeue -u $USER
#   tail -f ~/hsl/slurm_*.out
#
# Task ...-Phase3-TG-Teacher = the stage-5 env with the policy acting through a
# gait trajectory generator: the action is a 20-d residual (dphi 4, dp 12, dv 4)
# on top of GaitTGDecoder's open-loop leg and wheel targets, driven by the
# GaitClockCommand (feasible-cell library, 2.5 Hz). Privileged teacher obs
# (385) and teacher_critic obs; rewards swing_force, swing_clear, stance_load,
# stance_slip on top of the sprint set; sprint-lane curriculum. Plain PPO from
# scratch (no warm start, no init file). Spec:
# docs/superpowers/specs/2026-11-07-tg-teacher-design.md ; CHANGES.md, stage 5d.
#
# Logs: logs/him_rsl_rl/mjlab/highspeed/highspeed/<date>_p3_s5d_tg_teacher/
#   (TensorBoard events, model_<N>.pt every 250 iterations, params/deploy.yaml)
#
# Watch on TensorBoard (exact tags):
#   Episode_Reward/swing_force, swing_clear, stance_load, stance_slip, sprint_speed
#   Metrics/gait_clock/phase_lock_sum / phase_lock_cnt   (the ratio is the lock;
#       Train/phase_lock_ratio logs it per iteration)
#   Metrics/gait_clock/tg_clamp_frac_sum / tg_clamp_frac_cnt
#   Metrics/gait_clock/sprint_flat_cmd_sum, sprint_flat_v_sum, sprint_flat_cnt
#       (sprint envs on the flat column: commanded / achieved vx; the deficit
#       (cmd_sum - v_sum) / cnt is what widens the lane)
#   Metrics/twist/sprint_v_sum / sprint_cnt              (flat + rough sprint
#       speed; rough is capped at 4.5 m/s, so this reads <= 4.38 even for a
#       perfect tracker: context only)
#   Curriculum/speed_levels/speed_cap_x
#   Curriculum/sprint_lane/sprint_on_iter  (-1 while the lane is off)
#   Curriculum/sprint_lane/sprint_hi  (+0.25 per 50-iteration window whose flat
#       deficit is <= 0.3 m/s, max 6.0)
#   Curriculum/sprint_lane/sprint_win_mean_v, sprint_win_mean_cmd  (flat window means)
#   Curriculum/sprint_weight/sprint_speed_weight
#   Loss/entropy_coef  (0.01, drops to 0.003 once the lock ratio reaches 0.75)
#
# Go/no-go (spec section 7), relative to Curriculum/sprint_lane/sprint_on_iter:
#   1. lane still off (sprint_on_iter == -1) at iteration 2000 -> stop: the
#      exam is failing, not the gait.
#   2. lock <= 0.55 at sprint_on_iter + 500 -> stop, apply the
#      multiplicative-gate fallback (one more run, no more).
#   3. lock < 0.75 at sprint_on_iter + 1500 -> no-go.
#   4. at sprint_on_iter + 2000: Curriculum/sprint_lane/sprint_hi >= 5.5 and
#      flat deficit (Metrics/gait_clock/sprint_flat_cmd_sum - sprint_flat_v_sum)
#      / sprint_flat_cnt <= 0.3 m/s, else no-go. (The flat sums skip the first
#      1.5 s after each command change, so acceleration is not a deficit.)
#SBATCH --job-name=p3_s5d_t
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_%j.out
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-dhav}"
cd "${REPO:-$HOME/hsl}"

NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-5000}"
RUN_NAME="${RUN_NAME:-p3_s5d_tg_teacher}"

export PYTHONPATH="$PWD:${PYTHONPATH:-}" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1

echo "[tg-teacher] envs: $NUM_ENVS  iterations: $MAX_ITER  run: $RUN_NAME"
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher \
    --num_envs "$NUM_ENVS" --device cuda:0 --max_iterations "$MAX_ITER" \
    --experiment_name mjlab/dhav1w/highspeed --run_name "$RUN_NAME" \
    --logger tensorboard --headless "$@"
