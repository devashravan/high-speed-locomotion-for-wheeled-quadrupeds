#!/usr/bin/env bash
# S-RL3 (26 Nov): S-RL2 rewards, without the 1/share advantage scaling (S-RL0/1/2 drifted the whole policy ~0.01 KL per
# update, protected samples included, and got slower). 210 updates + watcher.
cd $HOME/claude_stab
tmux kill-session -t claude_srl2 2>/dev/null; tmux kill-session -t claude_srlw2 2>/dev/null; sleep 3
tmux new -d -s claude_srl3 "XT_S_ADVSCALE=0 XT_S_AUDIT=1 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 XT_S_RELAX=0.3 XT_S_WSPD=2.0 bash tools/s1rl_run.sh 210 4096 srl3"
tmux new -d -s claude_srlw3 "bash tools/s1rl_watch.sh srl3"
sleep 2; tmux ls | grep claude
