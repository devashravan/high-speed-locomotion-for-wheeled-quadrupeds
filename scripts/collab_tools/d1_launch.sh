#!/usr/bin/env bash
# Local: push the D step 1 tools, start them on Mars in tmux claude_d1, wait, fetch speed/d1_step1.txt.
# Usage: d1_launch.sh [wait]
cd "D:/inter iit/collab/tools"
if [ "${1:-}" != wait ]; then
  bash push_tools.sh d1_meas.py d1_run.sh posture_audit.py speed_sweep.py yaw_trans.py yaw_gate.py || exit 1
  bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =claude_d1 2>/dev/null && { echo "claude_d1 already exists"; exit 1; }; n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ "$n" -gt 0 ] && { echo "evaluators already running: $n"; exit 1; }; tmux new-session -d -s claude_d1 -c $PWD "bash tools/d1_run.sh" && echo "Started claude_d1"' || exit 1
fi
for i in $(seq 1 200); do
  bash mars_cmd.sh 'tmux has-session -t =claude_d1 2>/dev/null' || break
  [ $((i % 8)) -eq 0 ] && bash mars_cmd.sh 'cd claude_stab; grep -a "^===" speed/d1_step1.txt | tail -1; ls speed/d1/*/*/metrics.json 2>/dev/null | wc -l'
  sleep 30
done
bash mars_cmd.sh 'cat claude_stab/speed/d1_step1.txt' > d1_step1.txt 2>&1
grep -c . d1_step1.txt; grep -a "D1_\|FAILED\|Traceback" d1_step1.txt | head
