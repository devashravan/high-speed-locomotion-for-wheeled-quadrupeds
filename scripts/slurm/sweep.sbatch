#!/bin/bash -l
# Full A-H scenario sweep of one checkpoint on a compute node (CPU only).
#
#   sbatch scripts/slurm/sweep.sbatch <checkpoint glob> <out dir> [deploy.yaml]
#
# The glob is resolved when the job STARTS (newest match), so a sweep can be
# queued behind a training job before the run folder exists:
#
#   T=$(sbatch --parsable ... scripts/slurm/train.sbatch ...)
#   sbatch --dependency=afterany:$T scripts/slurm/sweep.sbatch \
#       'logs/him_rsl_rl/mjlab/dhav1w/<exp>/phase2/*_<run>/model_50_jit.pt' analysis/scenario_sweep_dhav1w/<tag>/model_50_jit
#
# Resumable: cases that already have metrics.json are skipped, so resubmitting
# fills in cases that crashed. Runs as many cases at once as the job has CPUs.
#SBATCH --job-name=dhav_sweep
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x_%j.out
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/slurm/_env.sh

[ $# -ge 2 ] || { echo "usage: sweep.sbatch <checkpoint glob> <out dir> [deploy.yaml]" >&2; exit 2; }
CKPT=$(ls -d $1 2>/dev/null | tail -1)
[ -n "$CKPT" ] || { echo "[sweep] no checkpoint matches $1" >&2; exit 2; }
OUT=$2
JOBS=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "[sweep] job ${SLURM_JOB_ID:-?} on $(hostname): $CKPT -> $OUT, $JOBS at once, $(date)"
if [ -n "${3:-}" ]; then
  scripts/eval_scenario_dhav1w.sh "$CKPT" --jobs "$JOBS" --out "$OUT" -- --deploy-cfg "$3"
else
  scripts/eval_scenario_dhav1w.sh "$CKPT" --jobs "$JOBS" --out "$OUT"
fi
echo "[sweep] done $(date)"
