#!/usr/bin/env bash
# Mars: gait / launch runs one after the other. Each run: its own tmux session, a REPORT-ONLY measured-law watcher
# (these runs are meant to change the gait: a dip is not a reason to stop) and the per-checkpoint evaluation.
# Usage: run_gait_chain.sh <TaskSuffix>:<base> ...     e.g. GaitFast:fast LaunchFast:fast GaitStab2:stab2
H=$HOME/claude_stab; cd $H
for item in "$@"; do
  task=${item%%:*}; base=${item#*:}; n=$(echo "$task" | tr 'A-Z' 'a-z')
  rm -f STOP_watch_$n
  tmux new-session -d -s claude_$n "bash $H/tools/run_task.sh $task $n"
  tmux new-session -d -s claude_w_$n "WM_NOSTOP=1 WM_LIST=\"25 50 75 100 125 150 174\" bash $H/tools/watch_meas.sh $n claude_$n"
  tmux new-session -d -s claude_ge_$n "bash $H/tools/gait_run_eval.sh $n $base"
  tmux new-session -d -s claude_tk_$n "bash $H/tools/track_eval.sh $n"       # forward command tracking table
  while tmux has-session -t claude_$n 2>/dev/null; do sleep 20; done
  # the GPU is free for the next run; this run's watcher and evaluation finish on their own
  ( for i in $(seq 1 120); do [ -f $H/speed/chk_${n}_174.done ] && break; sleep 30; done; touch $H/STOP_watch_$n ) &
done
wait
