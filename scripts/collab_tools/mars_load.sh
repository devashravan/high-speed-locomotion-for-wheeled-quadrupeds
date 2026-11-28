#!/usr/bin/env bash
# Read-only: load on Mars right now (evaluator processes, memory, who started them).
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'free -g | sed -n 2p; echo "python evaluators: $(pgrep -fc "python.*eval_scenario_dhav1w[.]py")  all matching: $(pgrep -fc "eval_scenario_dhav1w[.]py")"; uptime; tmux ls 2>/dev/null | grep claude; ps -eo pid,ppid,rss,etime,cmd --sort=-rss | grep "python.*eval_scenario" | grep -v grep | awk "{print \$3}" | sort -n | tail -1; ps -eo cmd | grep "python.*eval_scenario" | grep -v grep | sed "s/.*--out //" | cut -d" " -f1 | sed "s:/[^/]*$::" | sort | uniq -c | head -8; grep -a "exit\|Learning iteration" claude_stab/d2c.log | tail -2 | cut -c1-80'
