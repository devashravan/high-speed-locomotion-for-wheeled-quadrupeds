#!/usr/bin/env bash
# Mars queue 11 (24 Nov 06:30, Claude + GPT rounds 58-59): the matched gait pair with the speed exam floor at 6.0 m/s
# (Night56's exam stalled at 4.25 in the command-tracking defect zone and the sprint decayed to 28.4 s by update 750).
#   night56trotcap6  Phase4-Night56TrotCap6  flying-trot template, exam 6.0 -> 7.5
#   night56cap6      Phase4-Night56Cap6      half-bound template,  exam 6.0 -> 7.5
# Same Stab2-250 weights, seed 42, 4096 x 48, ITERS updates each (default 2000), one tools/night_watch.sh per arm.
# Stop before the next arm: touch ~/claude_stab/STOP_queue11
H=$HOME/claude_stab; cd $H; I=${ITERS:-2000}
LABELS=$(seq -s " " 250 250 $((I - 1)))" $((I - 1))"
for pair in "$@"; do
  [ -f $H/STOP_queue11 ] && { echo "STOP_queue11 before ${pair#*:}" >> $H/speed/queue11.log; break; }
  task=${pair%%:*}; n=${pair#*:}
  tmux new-session -d -s claude_nw_$n "bash $H/tools/night_watch.sh $n \"$LABELS\""
  echo "$(date +%H:%M) start $n ($I updates)" >> $H/speed/queue11.log
  bash $H/tools/run_task.sh $task $n $I
  echo "$(date +%H:%M) end $n: $(tail -1 $H/$n.log)" >> $H/speed/queue11.log
done
