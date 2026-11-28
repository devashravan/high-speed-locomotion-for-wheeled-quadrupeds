#!/usr/bin/env bash
# Local: final gate of d2g @1528 on Mars, one stage after the other (never two evaluator batches at once):
#   1. full Objective D screen (turns, tracking, sweep at four delays, posture)      -> d5_full_d2g.txt
#   2. knee-stop analysis on the saved traces (1076, d2f @1399, d2g @1528)            -> d10_knee.txt
#   3. judges' battery with noise on seeds 0-2 + obstacle wheel gap on 3 seeds        -> d12_d2g_1528.txt
# Usage: d16_gate.sh [from stage 1|2|3]
cd "D:/inter iit/collab/tools"
FROM=${1:-1}
if [ "$FROM" -le 1 ]; then bash d5_full.sh d2g 1528; fi
if [ "$FROM" -le 2 ]; then bash d10_run.sh b1d_1076 d2f232352_1399 d2g013509_1528 > /dev/null; grep -c . d10_knee.txt; fi
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes d12_noisy.sh d8_egap.sh deva_sweep.sh mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =claude_d12 2>/dev/null && { echo "claude_d12 exists"; exit 1; }; R=$(basename $(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2g | tail -1)); tmux new-session -d -s claude_d12 -c $PWD "bash tools/d12_noisy.sh d2g_1528 $PWD/ckpt/pkg_${R}_1528_c70/model_jit.pt" && echo "Started claude_d12"' || exit 1
for i in $(seq 1 160); do
  bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break
  [ $((i % 8)) -eq 0 ] && bash mars_cmd.sh 'grep -a "^===\|/93" claude_stab/speed/d12_d2g_1528.txt | tail -2 | cut -c1-150'
  sleep 30
done
bash mars_cmd.sh 'cat claude_stab/speed/d12_d2g_1528.txt' > d12_d2g_1528.txt 2>&1
grep -a "/93\|fails\|selfcol\|over all\|D12_\|FAIL" d12_d2g_1528.txt
