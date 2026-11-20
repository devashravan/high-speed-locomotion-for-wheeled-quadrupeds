#!/usr/bin/env bash
# Estimator probe for one donor policy: record a training set (seed 0) and a
# separate test set (seed 1, other rollouts), then fit and score the
# regressors. See scripts/mjlab/estimator_probe_record.py and
# scripts/mjlab/estimator_probe_fit.py.
#
#   scripts/estimator_probe.sh <TASK> <model_N_jit.pt> <OUT_DIR> [DEVICE]
#
#   scripts/estimator_probe.sh xTerra-Mjlab-Velocity-EstimatorProbeRobust3-Dhav1w-Phase3 \
#       ~/keep/robust3_1000/model_1000_jit.pt analysis/estimator_probe/robust3_1000 cuda:0
#
# Env overrides: TRAIN_ENVS (1024), TEST_ENVS (256), DURATION_S (60), EVERY (10),
# MODELS (ridge12,mlp12,mlp50), EPOCHS (40).
set -euo pipefail
if [[ $# -lt 3 ]]; then
  sed -n '2,15p' "$0"; exit 2
fi
TASK=$1; POLICY=$2; OUT=$3; DEVICE=${4:-cuda:0}
TRAIN_ENVS=${TRAIN_ENVS:-1024}; TEST_ENVS=${TEST_ENVS:-256}
DURATION_S=${DURATION_S:-60}; EVERY=${EVERY:-10}
MODELS=${MODELS:-ridge12,mlp12,mlp50}; EPOCHS=${EPOCHS:-40}
cd "$(dirname "$0")/.."
# xterra_loco is imported from the repo, not an installed package (train.py does the same).
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"

python scripts/mjlab/estimator_probe_record.py --task "$TASK" --policy "$POLICY" \
  --out "$OUT/train" --device "$DEVICE" --num-envs "$TRAIN_ENVS" \
  --duration-s "$DURATION_S" --every "$EVERY" --seed 0 2>&1 | tee "$OUT/record_train.log"
python scripts/mjlab/estimator_probe_record.py --task "$TASK" --policy "$POLICY" \
  --out "$OUT/test" --device "$DEVICE" --num-envs "$TEST_ENVS" \
  --duration-s "$DURATION_S" --every "$EVERY" --seed 1 2>&1 | tee "$OUT/record_test.log"
python scripts/mjlab/estimator_probe_fit.py "$OUT/train" --test "$OUT/test" \
  --out "$OUT/fit" --device "$DEVICE" --models "$MODELS" --epochs "$EPOCHS" 2>&1 | tee "$OUT/fit.log"
echo "summary: $OUT/fit/summary.md"
