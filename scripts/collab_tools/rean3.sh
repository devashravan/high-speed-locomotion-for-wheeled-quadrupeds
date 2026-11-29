#!/usr/bin/env bash
# Reanalysis 3: the full C screen on teammate B 8800 at its cap-4 package ("max" = 4.0 m/s), as a possible teacher.
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =claude_rean 2>/dev/null || tmux new -d -s claude_rean "bash tools/c1_screen.sh arpit_c4 ckpt/pkg_arpit_c4/model_jit.pt 18"; for i in $(seq 1 40); do [ -f speed/c1s_arpit_c4/done.txt ] && break; sleep 20; done; ~/venvs/dhav/bin/python tools/c1_sum.py arpit_c4 p1185 b1d_1076; grep -h "lin_vel_x" -A2 ckpt/pkg_arpit_c4/params/deploy.yaml | head -4' > rean3.txt 2>&1
cat rean3.txt
