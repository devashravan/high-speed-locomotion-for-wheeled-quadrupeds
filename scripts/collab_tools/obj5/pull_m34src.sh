#!/usr/bin/env bash
# Laptop: pull the live (m34-patched) env + joint_bc sources from Mars, and the .pre_m27 bases, into obj5/m34src/.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
mkdir -p m34src
B=claude_stab/m16p/xterra_loco/mjlab
scp -q -i "$K" $M:$B/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py m34src/env_m34.py
scp -q -i "$K" $M:$B/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py.pre_m27 m34src/env_pre_m27.py
scp -q -i "$K" $M:$B/rl/joint_bc.py m34src/bc_m34.py
scp -q -i "$K" $M:$B/rl/joint_bc.py.pre_m27 m34src/bc_pre_m27.py
md5sum m34src/*
ssh -T -i "$K" $M "md5sum $B/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py $B/rl/joint_bc.py; date +%H:%M; tail -c 300 claude_stab/obj5/qscreen.log; ls claude_stab/obj5/zero5_q[ab]_*.json 2>/dev/null"
