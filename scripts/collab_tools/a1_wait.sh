#!/usr/bin/env bash
# Wait until the A1 watcher is done (or the run died), then print the run's loss lines and the checkpoint table.
cd $HOME/claude_stab
until grep -q WATCH_DONE speed/a1_a1.txt 2>/dev/null; do
  sleep 30
  tmux has-session -t claude_a1w 2>/dev/null || break
done
grep -E "Traceback|a1 exit" a1.log | tail -3
grep -E "Learning iteration|kg_beta|kg_teacher_step_frac|kg_bc_all|kg_bc_thigh_calf|kg_bc_changed" a1.log | sed "s/\x1b\[[0-9;]*m//g" | awk '{$1=$1; print}' | paste - - - - - - | awk 'NR % 6 == 1 || NR > 54'
echo "#### checkpoints"
cat speed/a1_a1.txt
