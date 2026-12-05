#!/usr/bin/env bash
# Rebuild the stage-68 teacher f220 from the shipped m38 export and compare it with the shipped file (CPU, seconds).
# f220 = m38 @7296 with a knee-fold floor: the calf TARGET may not go below -2.2 rad (front) / -2.0 rad (rear);
# every other output is m38's own. Chosen by Steer-Search-Distil, round 2 (docs/METHOD.md, section 6).
set -e
cd "$(dirname "$0")/../.."
python train/teachers/steer.py checkpoints/67_m38/model_7296_jit.pt configs/67_m38/deploy.yaml /tmp/f220_rebuilt.pt "cf=-2.2,cr=-2.0"
python train/teachers/cmp_jits.py /tmp/f220_rebuilt.pt checkpoints/teachers/f220_for_m38a.pt
