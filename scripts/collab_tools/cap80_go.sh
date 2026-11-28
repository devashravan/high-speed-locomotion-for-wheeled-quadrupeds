#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh cap80_1076.sh > /dev/null
bash mars_cmd.sh 'cd claude_stab; ls ckpt/pkg_b1d_1076_c70; ls tools/s0_eval.py tools/peak_seeds.py; echo evals running $(pgrep -fc eval_scenario); grep -n "seeds\|SEEDS\|max_workers\|Pool" tools/s0_eval.py | head -8; tmux new -d -s claude_cap80 "bash tools/cap80_1076.sh"; sleep 2; tmux ls'
