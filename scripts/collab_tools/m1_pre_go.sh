#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh m1_pre.sh c1_screen.sh c1_sum.py ow_sum.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; hostname; df -h / | tail -1; echo "training: $(pgrep -fc "train[.]py")  evaluators: $(pgrep -fc eval_scenario)"; tmux has-session -t =claude_m1pre 2>/dev/null && echo "already running" || tmux new -d -s claude_m1pre "bash tools/m1_pre.sh"; for i in $(seq 1 80); do grep -q M1PRE_DONE speed/m1_pre.txt 2>/dev/null && break; tmux has-session -t =claude_m1pre 2>/dev/null || break; sleep 15; done; cat speed/m1_pre.txt; df -h / | tail -1' > m1_pre.txt 2>&1
grep -c . m1_pre.txt; tail -2 m1_pre.txt
