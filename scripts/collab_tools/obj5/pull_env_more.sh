#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
B=claude_stab/m16p/xterra_loco/mjlab/tasks/velocity/config/dhav1w
for f in phase4_arm20g_env_cfg.py phase4_arm8_env_cfg.py phase4_arm15_env_cfg.py phase4_arm21y_env_cfg.py; do
  scp -q -i "$K" $M:$B/$f m34src/$f
done
ls -la m34src/
