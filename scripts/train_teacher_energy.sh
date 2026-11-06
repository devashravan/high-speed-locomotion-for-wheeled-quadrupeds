#!/usr/bin/env bash
# Stage 5c, energy pass (spec section G): resume the best teacher checkpoint with
# half of the energy_eff bonus kept at speed (XT_TEACHER_ENERGY_RELAX=0.5), so
# the gait the probe picks is also the cheaper way to run it. Run AFTER the
# Task 8 probe gate passes on the first teacher; re-run the probe on this one.
#
#   cd ~/hsl && FROM=logs/him_rsl_rl/mjlab/highspeed/phase3/<run>_p3_s5c_teacher/model_<N>.pt \
#       sbatch scripts/train_teacher_energy.sh
#
# --resume_from is a FULL resume (weights, optimizer, iteration, curriculum,
# terrain levels), so keep NUM_ENVS at the teacher run's count (4096). MAX_ITER is
# ADDITIONAL on a resume (rsl_rl counts from the checkpoint's iteration).
#SBATCH --job-name=p3_s5c_te
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_%j.out
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-dhav}"
cd "${REPO:-$HOME/hsl}"

: "${FROM:?set FROM=<teacher model_N.pt to resume from>}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITER="${MAX_ITER:-1000}"
RUN_NAME="${RUN_NAME:-p3_s5c_teacher_e}"
export XT_TEACHER_ENERGY_RELAX="${XT_TEACHER_ENERGY_RELAX:-0.5}"

[[ -f "$FROM" ]] || { echo "[teacher-e] missing $FROM"; exit 1; }

export PYTHONPATH="$PWD:${PYTHONPATH:-}" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1

echo "[teacher-e] from: $FROM  envs: $NUM_ENVS  iterations: +$MAX_ITER  run: $RUN_NAME  energy_relax: $XT_TEACHER_ENERGY_RELAX"
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Teacher \
    --num_envs "$NUM_ENVS" --device cuda:0 --max_iterations "$MAX_ITER" \
    --experiment_name mjlab/dhav1w/highspeed --run_name "$RUN_NAME" \
    --logger tensorboard --headless --resume_from "$FROM" "$@"
