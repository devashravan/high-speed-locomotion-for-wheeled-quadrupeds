#!/usr/bin/env bash
# Mars queue 9 (24 Nov): replicates of the measured-law control (Phase4-MeasFast from Stab2-250) with other
# seeds, 125 updates each (labels 25, 50, 75, 100, 124). Question: is "50 live updates on the measured law buy
# +11 of 70 sweep runs for 0.1 s of sprint" a property of the recipe or of one run (seed 42)?
# After each run: the measured-law deva sweep (groups A, C, E, G, H) of labels 50, 75, 100 and the tracking table.
# Usage: queue9.sh <tmux session to wait for, or -> <seed> ...
H=$HOME/claude_stab; cd $H
W="$1"; shift
if [ "$W" != "-" ]; then while tmux has-session -t "$W" 2>/dev/null; do sleep 10; done; fi
for s in "$@"; do
  n=measfast_s$s
  bash tools/run_task_seed.sh MeasFast $n 125 $s
  # CPU evaluation in its own session, so that the next seed can train
  tmux new-session -d -s claude_ev_$n "bash $H/tools/sweep3.sh $n \"50 75 100\" A,C,E,G,H 10 > $H/speed/sweep_$n.log 2>&1; bash $H/tools/track_eval.sh $n \"50 75 100\""
done
echo "QUEUE9_DONE $*" >> $H/speed/queue9.done
