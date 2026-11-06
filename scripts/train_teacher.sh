#!/usr/bin/env bash
# Stage 5c, step 1: train the clock-conditioned TEACHER on the cluster (sbatch).
#
#   scp runs/p3_s5b/teacher_init.pt <user>@<cluster>:~/hsl/runs/p3_s5b/   # from the laptop
#   cd ~/hsl && git pull && sbatch scripts/train_teacher.sh && squeue -u $USER
#   tail -f ~/hsl/slurm_*.out
#
# Task ...-Phase3-Teacher = the stage-5 env + a privileged "teacher" obs group
# (actor layout x 6 frames | true base velocity | wheel contacts | gait clock)
# + a "teacher_critic" group (critic terms + clock) + the GaitClockCommand
# (bound / gallop sampled per env, 3.0-4.5 Hz, flight-capable swing duties)
# + three clock rewards (swing clearance profile, swing unload, stance load)
# in place of the clock-free bound_gait. Plain PPO. See CHANGES.md, stage 5c,
# "Teacher run 1" for why run 1 (clock_gait, 2.5-4.0 Hz) learned nothing.
#
# Starts from model_9799 widened to the teacher input (make_teacher_init.py):
# XTERRA_WARM_START loads actor + critic strictly, XTERRA_WARM_START_CURRICULUM
# carries the donor's exam cap (3.7 m/s) and terrain levels so the run does not
# re-certify from 0.5 m/s. Per-env buffers (terrain levels) only survive at the
# donor's env count (model_9799 ran 4096 envs), so NUM_ENVS defaults to 4096;
# NUM_ENVS=2048 still restores the scalar cap but restarts terrain levels.
#
# Watch on TensorBoard: Episode_Reward/clock_swing_clear and clock_swing_unload
# (both pay a grounded wheel partially since run 3, so judge the CLIMB from the
# iteration 100-200 level), Episode_Reward/wheel_air_time,
# Metrics/gait_clock/phase_lock_sum / phase_lock_cnt (the ratio: 0.50 =
# ignoring the clock; the probe gate wants > 0.8),
# Metrics/twist/sprint_v_sum / sprint_cnt (achieved sprint speed; 9799 sits at
# 3.7-4.0 here, the probe reads the real top speed), Curriculum/speed_levels/
# speed_cap_x (starts at the donor's 3.7). KILL the job if swing_clear, swing_unload,
# wheel_air_time and the lock ratio have all stayed flat by iteration 800.
#SBATCH --job-name=p3_s5c_t
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_%j.out
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-dhav}"
cd "${REPO:-$HOME/hsl}"

INIT="${INIT:-runs/p3_s5b/teacher_init.pt}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-3500}"
RUN_NAME="${RUN_NAME:-p3_s5c_teacher}"
# STARTING learning rate (the adaptive KL schedule takes over from there). A
# fresh Adam state steps every weight by ~lr on its first updates, which at the
# stock 1e-3 took the widened 9799 from 5.3 to 2.7 m/s in three iterations on
# the laptop smoke run; 1e-4 kept it at 5.3 m/s.
LR="${LR:-1e-4}"
# 1.0 = the energy bonus is off at speed (stage 5 default); the energy pass
# (train_teacher_energy.sh) resumes with 0.5.
export XT_TEACHER_ENERGY_RELAX="${XT_TEACHER_ENERGY_RELAX:-1.0}"

[[ -f "$INIT" ]] || { echo "[teacher] missing $INIT (scp it from the laptop: runs/p3_s5b/teacher_init.pt)"; exit 1; }

export PYTHONPATH="$PWD:${PYTHONPATH:-}" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1
export XTERRA_WARM_START="$INIT" XTERRA_WARM_START_CURRICULUM=1

echo "[teacher] init: $INIT  envs: $NUM_ENVS  iterations: $MAX_ITER  lr: $LR  run: $RUN_NAME  energy_relax: $XT_TEACHER_ENERGY_RELAX"
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Teacher \
    --num_envs "$NUM_ENVS" --device cuda:0 --max_iterations "$MAX_ITER" --learning_rate "$LR" \
    --experiment_name mjlab/dhav1w/highspeed --run_name "$RUN_NAME" \
    --logger tensorboard --headless "$@"
