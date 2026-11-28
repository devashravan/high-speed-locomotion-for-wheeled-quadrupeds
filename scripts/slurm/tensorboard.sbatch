#!/bin/bash -l
# TensorBoard as a small job (1 CPU), so nothing long-running sits on the
# login node.
#
#   sbatch scripts/slurm/tensorboard.sbatch [port] [logdir]
#   grep "tunnel" logs/slurm/dhav_tb_<jobid>.out     # prints the ssh -L line
#
#SBATCH --job-name=dhav_tb
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/%x_%j.out
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/slurm/_env.sh

PORT=${1:-6011}
LOGDIR=${2:-logs/him_rsl_rl}
NODE=$(hostname)
echo "[tb] job ${SLURM_JOB_ID:-?} on ${NODE}, port ${PORT}, logdir ${LOGDIR}"
echo "[tb] tunnel from the laptop: ssh -N -L ${PORT}:${NODE}:${PORT} <user>@<login node ip>   then open http://localhost:${PORT}"
tensorboard --logdir "$LOGDIR" --port "$PORT" --bind_all
