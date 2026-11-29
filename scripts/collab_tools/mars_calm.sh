#!/usr/bin/env bash
# Mars is out of memory (my three jobs overlapped). Stop ONLY my teammate B test tree (paths under claude_stab, pkg_arpit_c6),
# parents first; leave the a1d checkpoint watcher running. Then show the state.
for pat in "[t]eacher_test.sh" "[a]rpit_go.sh" "[t]t_stops_arpit_c6" "claude_stab/ckpt/[p]kg_arpit_c6" "um_push/[a]rpit_c6" "[t]eacher_arpit_c6"; do
  pkill -u mars -f "$pat"
done
sleep 5
uptime; free -g | head -2
ps -u mars -o args= | grep -E "claude_stab" | grep -v grep | awk '{print $2, $3}' | sort | uniq -c | sort -rn | head -8
tmux ls 2>/dev/null | grep claude
