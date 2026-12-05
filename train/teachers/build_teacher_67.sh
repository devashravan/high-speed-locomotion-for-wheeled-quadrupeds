#!/usr/bin/env bash
# Rebuild the stage-67 teacher g04 from the shipped m36b export and compare it with the shipped file (CPU, seconds).
# g04 = m36b @6997 + front thigh targets (action columns 1 and 5) offset by -0.04 rad, gated by the forward command
# (0 below 5.0 m/s, linear to full at 6.5 m/s). Chosen by Steer-Search-Distil (docs/METHOD.md, section 6).
set -e
cd "$(dirname "$0")/../.."
python train/teachers/gjoff.py checkpoints/66_m36b/model_6997_jit.pt /tmp/g04_rebuilt.pt "1:-0.04,5:-0.04" 5.0 6.5
python train/teachers/cmp_jits.py /tmp/g04_rebuilt.pt checkpoints/teachers/g04_for_m38.pt
