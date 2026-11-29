#!/usr/bin/env bash
# Objective A1d (27 Nov, the team lead "start 300 update run of the control one"): same as a1c (normal weighting) but 300
# updates: beta 1.0 x10, 0.5 x15, 0.25 x15, 0 x260; from YS3-620. Watcher tests every 40th update and the last one.
cd $HOME/claude_stab
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
df -h ~ | tail -1
rm -f speed/a1_a1d.txt speed/a1_a1d_done.txt
tmux new -d -s claude_a1d "XT_KG_WCHG=1 XT_W2A_BETA=1.0:10,0.5:15,0.25:15,0:260 bash tools/a1_run.sh 300 4096 a1d"
sleep 2
tmux new -d -s claude_a1dw "XT_A1_EVERY=40 bash tools/a1_watch.sh a1d"
tmux ls | grep claude_a1d
echo LAUNCHED
