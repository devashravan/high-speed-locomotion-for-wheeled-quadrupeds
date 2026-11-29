#!/usr/bin/env bash
# The team lead 27 Nov ~03:00: "stop this training its enough". Stop the a1d run (mine only), then test its saved checkpoints
# (every 40th + the last saved one; tracking and turn on the last).
cd $HOME/claude_stab
tmux kill-session -t claude_a1d 2>/dev/null
sleep 2
PAT="train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjA1.*--run_name a1d"
pkill -TERM -f "$PAT"
sleep 8
pgrep -f "$PAT" > /dev/null && pkill -KILL -f "$PAT"
sleep 2
echo "still running: $(pgrep -f "$PAT" | wc -l)"
echo "a1d exit stopped-by-user $(date)" >> a1d.log
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1d | tail -1)
LAST=$(ls $R/model_*_jit.pt | sort -V | tail -1 | sed -n "s/.*model_\([0-9]*\)_jit\.pt$/\1/p")
echo "run dir $R ; last saved checkpoint $LAST ; $(ls $R/model_*_jit.pt | wc -l) jits"
tmux new -d -s claude_a1d "XT_A1_EVERY=40 XT_A1_LAST=$LAST bash tools/a1_watch.sh a1d"
sleep 2
tmux ls | grep claude
nvidia-smi --query-gpu=memory.used --format=csv,noheader
free -g | sed -n 2p
