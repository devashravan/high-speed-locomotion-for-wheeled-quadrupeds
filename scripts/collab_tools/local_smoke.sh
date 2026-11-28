#!/usr/bin/env bash
# Local check that the TQF 769 dash command runs (2 s, no viewer).
cd "D:/inter iit/rith-eval-local"
export PYTHONPATH="D:/inter iit/rith-eval-local" CUDA_VISIBLE_DEVICES=-1
"D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" scripts/eval_scenario_dhav1w.py \
  --policy "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/tqf_769_c70/model_jit.pt" --name smoke \
  --leg-curve measured --obs-noise 1 --noise-seed 0 --heading-hold line --cmd-vel 6.5 0 0 --duration 2 --no-plot \
  --out "C:/Users/acer/AppData/Local/Temp/claude_tqf_smoke" 2>&1 | tail -4
rm -rf "C:/Users/acer/AppData/Local/Temp/claude_tqf_smoke"
