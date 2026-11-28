#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh m2_checks.sh m2_probe.py rec_eval.py posture_audit.py ow_sum.py deva_sweep.sh sweep93.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; hostname; df -h / | tail -1; echo "training: $(pgrep -fc "train[.]py")  evaluators: $(pgrep -fc eval_scenario)"; tmux has-session -t =claude_m2 2>/dev/null && echo "already running" || tmux new -d -s claude_m2 "bash tools/m2_checks.sh"; sleep 2; tmux ls | grep claude_m2'
for i in $(seq 1 120); do
  bash mars_cmd.sh 'grep -q M2_DONE claude_stab/speed/m2_checks.txt 2>/dev/null' && break
  bash mars_cmd.sh 'tmux has-session -t =claude_m2 2>/dev/null' || break
  sleep 30
done
bash mars_cmd.sh 'cat claude_stab/speed/m2_checks.txt; df -h / | tail -1' > m2_checks.txt 2>&1
grep -c . m2_checks.txt; tail -2 m2_checks.txt
