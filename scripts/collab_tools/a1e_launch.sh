#!/usr/bin/env bash
# the team lead 27 Nov: "Finish the 70 updates". Continue a1d from its checkpoint 850 for 70 more updates (run a1e):
# same teacher (YS3-620 + wrapper s15), same weight 1, beta 0 throughout, then the checkpoint watcher.
cd $HOME/claude_stab
pgrep -f "train.py --task" > /dev/null && { echo "a training job is already running, not starting"; exit 1; }
INIT=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1d | tail -1)/model_850.pt
ls -la $INIT || exit 1
free -g | sed -n 2p
rm -f speed/a1_a1e.txt speed/a1_a1e_done.txt
tmux kill-session -t claude_a1e 2>/dev/null
tmux new -d -s claude_a1e "XT_A1_INIT=$INIT XT_KG_WCHG=1 XT_W2A_BETA=0:70 bash tools/a1_run.sh 70 4096 a1e; XT_A1_EVERY=40 bash tools/a1_watch.sh a1e"
sleep 60
tmux ls | grep claude
tail -c 1500 a1e.log
