#!/usr/bin/env bash
# Local: download a checkpoint of an Objective E run from Mars and zip it as a package in the repo's runs/ folder
# (model_<N>_jit.pt, model_<N>.pt, params/ = the base's deploy files, limit 7.0, kp / kd unchanged, README.txt).
# Usage: pkg_e.sh <run> <ckpt> <readme text file>      -> runs/<run>_<ckpt>_c70.zip
set -u
RN=${1:?run}; M=${2:?ckpt}; RD=${3:?readme}
REPO="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
PY="$REPO/.venv/Scripts/python.exe"
N=${RN}_${M}_c70; D="$REPO/runs/$N"
R=$(ssh -i ~/.ssh/mars_claude -o BatchMode=yes mars@10.61.0.192 "basename \$(ls -d claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN | tail -1)")
[ -n "$R" ] || { echo "run dir not found"; exit 1; }
[ -f "$RD" ] || { echo "readme file missing"; exit 1; }
mkdir -p "$D" && rm -rf "$D/params" && cp -r "$REPO/runs/d2g_1528_c70/params" "$D/" || exit 1
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes "mars@10.61.0.192:claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/$R/model_$M.pt" "mars@10.61.0.192:claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/$R/model_${M}_jit.pt" "$D/" || exit 1
cp "$RD" "$D/README.txt"
( cd "$D" && md5sum model_${M}_jit.pt model_$M.pt >> README.txt )
( cd "$REPO/runs" && rm -f "$N.zip" && "$PY" -c "import shutil,sys; shutil.make_archive(sys.argv[1], 'zip', '.', sys.argv[1])" "$N" )
ls -la "$REPO/runs/$N.zip" | awk '{print $5, $NF}'
