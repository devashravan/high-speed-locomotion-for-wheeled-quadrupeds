#!/usr/bin/env bash
# Launch Y0, Y1A, Y1B in parallel (26 Nov), 210 updates each (10 critic warm-up + 200), 4096 envs.
cd $HOME/claude_stab
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_ysmoke logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_ysmoke2
for pair in "Y0 y0" "Y1A y1a" "Y1B y1b"; do
  set -- $pair
  tmux new -d -s claude_$2 "bash tools/y_run.sh $1 210 4096 $2"
  sleep 20
done
