#!/usr/bin/env bash
# Training machine: run a smoothing-panel script. Usage: bash run_sp.sh <script.py> [args]  (from ~/claude_stab/smooth_opt)
H=$HOME/claude_stab
export SP_PY=$HOME/venvs/dhav/bin/python SP_EV=$H/rith_slope SP_PARENT=${SP_PARENT:-$H/slope_opt/m17a} SP_JOBS=${SP_JOBS:-16} SP_OMP=1 SP_KEEP=0 MUJOCO_GL=egl PYTHONUTF8=1
cd $H/smooth_opt
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 700 ] || { echo "SP_FAIL disk low"; exit 1; }
exec $SP_PY -W ignore "$@"
