#!/bin/bash -l
# Training job for the Slurm cluster (the login node is for editing and job
# management only; training runs on a compute node).
#
#   mkdir -p logs/slurm
#   sbatch --job-name=b3h scripts/slurm/train.sbatch \
#       --task <task id> --experiment_name <exp> --run_name <name> \
#       --warm_start <ckpt.pt> --logger tensorboard
#
# Every argument goes to scripts/mjlab/train.py unchanged. Python env:
# DHAV_ENV = a venv folder (has bin/activate) or a conda env name (default
# "dhav"). Override resources on the sbatch line, e.g. --time=12:00:00.
#SBATCH --job-name=dhav_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/%x_%j.out
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/slurm/_env.sh

echo "[train] job ${SLURM_JOB_ID:-?} on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-?}, $(date)"
python scripts/mjlab/train.py "$@"
echo "[train] done $(date)"
