#!/usr/bin/env bash
# Local smoke check of the YS3-620 packages (26 Nov): turn at 1 rad/s (cap 6.0 package) and 100 m dash (cap 6.5 package).
cd "/d/inter iit/rith-eval-local"
P="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
R="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs"
export PYTHONPATH="D:/inter iit/rith-eval-local"
"$P" scripts/eval_scenario_dhav1w.py --policy "$R/ys3_620_c60/model_620_jit.pt" --name y620 --leg-curve measured --no-plot \
  --obs-noise 1 --noise-seed 0 --cmd-vel 0 0 1 --duration 8 --out out/ys3_620_yaw_check > /dev/null 2>&1
"$P" scripts/eval_scenario_dhav1w.py --policy "$R/ys3_620_c65/model_620_jit.pt" --name d65 --leg-curve measured --no-plot \
  --obs-noise 1 --noise-seed 0 --heading-hold line --cmd-vel max 0 0 --distance 100 --out out/ys3_620_dash65_check 2>&1 \
  | grep -E "settle 1 s|dash [0-9]"
"$P" "D:/inter iit/collab/tools/yaw_check_local.py" out/ys3_620_yaw_check
