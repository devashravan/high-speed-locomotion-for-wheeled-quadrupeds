#!/usr/bin/env bash
# Local, read-only: what exploration noise (action std) did run m2a train with, and what the launcher does about it.
cd "D:/inter iit/collab/tools"
bash ub_cmd.sh "cd \$HOME/claude_stab; grep -a -i 'action std\|std .*frozen\|XT_STD' m2a.log | head -5 | cut -c1-300; grep -n 'XT_STD' tools/b1_run.sh | cut -c1-200; grep -a 'Mean action noise std\|action_std\|noise std' m2a.log | tail -2 | cut -c1-160; grep -n 'XT_STD' xterra_loco/mjlab/rl/joint_bc.py | head -8 | cut -c1-200"
