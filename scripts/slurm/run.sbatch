#!/bin/bash -l
# Run any command on a compute node with the project's env (bash, not the
# /bin/sh that ``sbatch --wrap`` uses, which has no ``source``).
#
#   sbatch --job-name=clear_b3g --cpus-per-task=2 --mem=8G --time=01:00:00 \
#       scripts/slurm/run.sbatch python scripts/self_clearance_dhav1w.py --policy <p> --label b3g_50
#SBATCH --job-name=dhav_run
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x_%j.out
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/slurm/_env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "[run] job ${SLURM_JOB_ID:-?} on $(hostname): $*"
"$@"
echo "[run] done $(date)"
