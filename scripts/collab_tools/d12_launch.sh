#!/usr/bin/env bash
# Local: push the repaired deva_sweep.sh + d12_noisy.sh + d8_egap.sh, run d12 on Mars (tmux claude_d12), wait, fetch.
cd "D:/inter iit/collab/tools"
if [ "${1:-}" != wait ]; then
  bash mars_cmd.sh 'n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ "$n" -gt 0 ] && { echo "evaluators running: $n (not pushing)"; exit 1; }; tmux has-session -t =claude_d12 2>/dev/null && { echo "claude_d12 exists"; exit 1; }; exit 0' || exit 1
  scp -q -i ~/.ssh/mars_claude -o BatchMode=yes deva_sweep.sh d12_noisy.sh d8_egap.sh mars@10.61.0.192:claude_stab/tools/ || exit 1
  bash mars_cmd.sh 'cd claude_stab; tmux new-session -d -s claude_d12 -c $PWD "bash tools/d12_noisy.sh" && echo "Started claude_d12"' || exit 1
fi
for i in $(seq 1 160); do
  bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break
  [ $((i % 8)) -eq 0 ] && bash mars_cmd.sh 'tail -2 claude_stab/speed/d12_noisy.txt | cut -c1-150'
  sleep 30
done
bash mars_cmd.sh 'cat claude_stab/speed/d12_noisy.txt' > d12_noisy.txt 2>&1
bash mars_cmd.sh 'cat claude_stab/speed/d8_egap.txt' > d8_egap.txt 2>&1
cat d12_noisy.txt
