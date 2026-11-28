#!/usr/bin/env bash
# Local test of knee_check.py in rith-eval-local on YS3-620 cap 7 and on Robust3 (1 seed each).
cd "D:/inter iit/rith-eval-local"
export PYTHONPATH="D:/inter iit/rith-eval-local" CUDA_VISIBLE_DEVICES=-1
PY="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
cp "D:/inter iit/collab/tools/knee_check.py" scripts/knee_check.py
"$PY" scripts/knee_check.py "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/ys3_620_c70/model_jit.pt" --seeds 1 --out out/knee_check_ys3
"$PY" scripts/knee_check.py "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/rith_robust3/model_1000_jit.pt" --seeds 1 --out out/knee_check_r3
