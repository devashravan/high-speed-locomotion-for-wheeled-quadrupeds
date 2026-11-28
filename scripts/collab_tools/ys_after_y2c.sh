#!/usr/bin/env bash
# When Y2C finishes: stop the Y2 chain (Y2B / Y2A are no longer the priority), then run the W4-Y distillation.
cd $HOME/claude_stab
until grep -q "y2c exit" y2c.log 2>/dev/null; do sleep 20; done
tmux kill-session -t claude_ychain 2>/dev/null
sleep 10
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_y2b
bash tools/ys_run.sh ys
