#!/usr/bin/env bash
# Mars queue 10 (24 Nov night, Claude + GPT round 56): two gait arms on the same all-terrain curriculum, back to back.
#   night56      Phase4-Night56      half-bound template  (FL, FR, RL, RR onsets 7, 9, 0, 0 of a 16-tick / 320 ms cycle)
#   night56trot  Phase4-Night56Trot  flying-trot template (0, 8, 8, 0)
# Both: warm start Stab2-250, seed 42, 4096 x 48, ITERS updates (default 2500), each with its own night_watch.sh
# (TensorBoard blocks + quick checks + measured PS suite every 250 updates; at most 4 evaluator processes per watcher).
# Stop the second arm before it starts: touch ~/claude_stab/STOP_queue10
H=$HOME/claude_stab; cd $H; I=${ITERS:-2500}
LABELS=$(seq -s " " 250 250 $((I - 1)))" $((I - 1))"
for pair in Night56:night56 Night56Trot:night56trot; do
  [ -f $H/STOP_queue10 ] && { echo "STOP_queue10 before ${pair#*:}" >> $H/speed/queue10.log; break; }
  task=${pair%%:*}; n=${pair#*:}
  tmux new-session -d -s claude_nw_$n "bash $H/tools/night_watch.sh $n \"$LABELS\""
  echo "$(date +%H:%M) start $n ($I updates)" >> $H/speed/queue10.log
  bash $H/tools/run_task.sh $task $n $I
  echo "$(date +%H:%M) end $n: $(tail -1 $H/$n.log)" >> $H/speed/queue10.log
done
