#!/usr/bin/env bash
# Laptop: build X6 with k 3 / 4, upload, run cmd 2-6 at W 34 / 28 (12 seeds) on Mars; pull zero5_x6k3/4.json.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
for k in 3 4; do
  mkdir -p pk/x6k$k; cp pk/x5500/deploy.yaml pk/x6k$k/
  "$PY" -W ignore x6teach.py pk/x5500/final.pt pk/id/final.pt pk/x6k$k/final.pt $k
  ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_x6k$k"
  scp -q -i "$K" pk/x6k$k/final.pt pk/x6k$k/deploy.yaml $M:claude_stab/ckpt/pkg_x6k$k/
done
ssh -i "$K" $M "cd claude_stab/obj5; export Z5_PY=\$HOME/venvs/dhav/bin/python Z5_EV=\$HOME/claude_stab/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1 Z5_CELLS=cmd2,cmd3,cmd4,cmd5,cmd6; \$Z5_PY -W ignore zero5.py run x6k3=\$HOME/claude_stab/ckpt/pkg_x6k3 x6k4=\$HOME/claude_stab/ckpt/pkg_x6k4 0-11 34,28 > x6k34.log 2>&1; tail -1 x6k34.log"
for k in 3 4; do scp -q -i "$K" $M:claude_stab/obj5/zero5_x6k$k.json .; done
python trk_table.py 34,28 x6k2 x6k3 x6k4
