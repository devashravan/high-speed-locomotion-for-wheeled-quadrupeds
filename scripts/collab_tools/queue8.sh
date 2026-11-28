#!/usr/bin/env bash
# Mars queue 8 (24 Nov): the anti-drift arms (Claude + Codex round 52 / 53). Waits for a tmux session to end, then
# runs the tasks as a gait chain (training session + report-only watcher + per-checkpoint sprint / gait / tracking).
# Usage: queue8.sh <tmux session to wait for, or -> <Task:base> ...      log: ~/claude_stab/gchain8_<first task>.log
H=$HOME/claude_stab; cd $H
W="$1"; shift
if [ "$W" != "-" ]; then while tmux has-session -t "$W" 2>/dev/null; do sleep 10; done; fi
n=$(echo "${1%%:*}" | tr 'A-Z' 'a-z')
bash $H/tools/run_gait_chain.sh "$@" > $H/gchain8_$n.log 2>&1
