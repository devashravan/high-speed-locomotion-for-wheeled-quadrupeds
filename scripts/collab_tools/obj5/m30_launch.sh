#!/usr/bin/env bash
# Laptop: launch m30 on Mars (m30_setup.sh go 400 0.25), then the +100 check and the full eval chain in tmux.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -Pm / | tail -1; tmux ls 2>/dev/null | grep claude"
ssh -i "$K" $M "bash claude_stab/obj5/m30_setup.sh go 400 0.25 2>&1 | tail -4"
ssh -i "$K" $M "tmux new -d -s claude_m30c100 'bash claude_stab/obj5/m30_check100.sh'; tmux new -d -s claude_m30eval 'bash claude_stab/obj5/m30_eval.sh'; sleep 90; tmux ls | grep claude; tail -c 2000 claude_stab/m16p/m30.log | tr '\r' '\n' | grep -a 'Learning iteration\|ETA\|Error\|Traceback' | tail -3; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"
