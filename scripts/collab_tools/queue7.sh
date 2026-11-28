#!/usr/bin/env bash
# Mars queue (24 Nov 02:40): after the run that is training now ($1 = its run name): the cruise arms for the
# tracking defect, then the critic warm-up test, then stride weights x10. One GPU, one run at a time.
# Usage: queue7.sh <running run name> <Task:base> ...
H=$HOME/claude_stab; cd $H
CUR="$1"; shift
# the running run was started by the chain this queue replaces: end its report-only watcher once 174 is judged
( for i in $(seq 1 120); do [ -f $H/speed/chk_${CUR}_174.done ] && break; sleep 30; done; touch $H/STOP_watch_$CUR ) &
while tmux has-session -t claude_$CUR 2>/dev/null; do sleep 15; done
bash $H/tools/run_gait_chain.sh "$@" > $H/gchain7.log 2>&1 &
CH=$!
for item in "$@"; do
  n=$(echo "${item%%:*}" | tr 'A-Z' 'a-z')
  until tmux has-session -t claude_$n 2>/dev/null || [ -f $H/$n.log ]; do sleep 15; done
  while tmux has-session -t claude_$n 2>/dev/null; do sleep 15; done
done
bash $H/tools/run_task.sh MeasFastF25 measfastf25 75
bash $H/tools/run_task.sh MeasFastF100 measfastf100 150
wait $CH
