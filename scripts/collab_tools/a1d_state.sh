#!/usr/bin/env bash
# state of the a1d run (read only)
date +%H:%M
tmux ls 2>/dev/null | grep claude
echo "--- processes"
pgrep -af "a1_run|a1_watch|a1d_|train|eval_scenario" | cut -c1-170 | head -20
echo "--- last checkpoints"
ls -t ~/claude_stab/xterra_loco/logs/rsl_rl/*/*a1d*/model_*.pt 2>/dev/null | head -4
echo "--- log tail"
ls -t ~/claude_stab/logs/*a1d* 2>/dev/null | head -3
echo "--- mem / disk"
free -g | sed -n 2p
df -h /home | tail -1
