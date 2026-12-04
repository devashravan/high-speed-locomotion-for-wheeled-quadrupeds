#!/usr/bin/env bash
# Laptop: full zero5 battery (all cells, W 35 / 34 / 33, 12 seeds) of X6 k3 on Mars (label x6k3b), then pull.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "cd claude_stab/obj5; export Z5_PY=\$HOME/venvs/dhav/bin/python Z5_EV=\$HOME/claude_stab/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1; \$Z5_PY -W ignore zero5.py run x6k3b=\$HOME/claude_stab/ckpt/pkg_x6k3 0-11 35,34,33 > x6k3b.log 2>&1; tail -1 x6k3b.log; df -Pm / | tail -1"
scp -q -i "$K" $M:claude_stab/obj5/zero5_x6k3b.json .
python rank_any.py m26_6000 x5500f x6k3b
python fail_cells.py x6k3b | grep -v "keys\|{"
