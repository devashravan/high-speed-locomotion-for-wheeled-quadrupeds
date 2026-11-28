#!/usr/bin/env bash
date +%H:%M; uptime; free -g | head -3; df -h ~ | tail -1
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "--- my python processes (count, total RSS GB)"
ps -u mars -o rss=,args= | grep -E "claude_stab|eval_scenario|train.py" | grep -v grep | awk '{s+=$1; n++} END {printf "%d processes, %.1f GB\n", n, s/1048576}'
ps -u mars -o pid=,rss=,etime=,args= | grep -E "eval_scenario|train.py|stop_eval|s0_eval" | grep -v grep | cut -c1-150 | head -12
echo "--- kernel OOM lines"
dmesg 2>/dev/null | grep -i -E "out of memory|oom-kill|killed process" | tail -5
journalctl -k --since "40 min ago" 2>/dev/null | grep -i -E "out of memory|killed process" | tail -5
tail -3 $HOME/claude_stab/a1d.log | cut -c1-200
