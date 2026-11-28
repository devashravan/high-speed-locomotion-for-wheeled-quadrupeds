#!/usr/bin/env bash
# Local: run the full Objective D screen on Mars for named checkpoints of a D2 run (tmux claude_d5s), wait, fetch.
# Usage: d5_full.sh <run> <ckpt> [...]     or     d5_full.sh <run> wait
cd "D:/inter iit/collab/tools"
RN=${1:?run}; shift
if [ "${1:-}" != wait ]; then
  bash push_tools.sh d5_watch.sh d1_meas.py d2_delay.py d3_sweep.py posture_audit.py || exit 1
  bash mars_cmd.sh "cd claude_stab; tmux has-session -t =claude_d5s 2>/dev/null && { echo 'claude_d5s already exists'; exit 1; }; tmux new-session -d -s claude_d5s -c \$PWD 'bash tools/d5_watch.sh full $RN $*' && echo 'Started claude_d5s: full $RN $*'" || exit 1
fi
for i in $(seq 1 240); do
  bash mars_cmd.sh 'tmux has-session -t =claude_d5s 2>/dev/null' || break
  [ $((i % 8)) -eq 0 ] && bash mars_cmd.sh "grep -a '^===' claude_stab/speed/d5_${RN}_full.txt | tail -1"
  sleep 30
done
bash mars_cmd.sh "cat claude_stab/speed/d5_${RN}_full.txt" > d5_full_$RN.txt 2>&1
grep -c . d5_full_$RN.txt; grep -a "D5_WATCH\|FAILED\|Traceback" d5_full_$RN.txt | head
