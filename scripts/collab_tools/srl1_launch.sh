#!/usr/bin/env bash
# S-RL1 (26 Nov, the team lead: no 40 rad/s cap): Arm21S1 with the normal +-45 wheel clip, no request cost, actual wheel-speed
# cost only above 45 rad/s. Everything else as S-RL0. 210 updates + checkpoint watcher.
cd $HOME/claude_stab
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_srl0
tmux new -d -s claude_srl1 "XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 bash tools/s1rl_run.sh 210 4096 srl1"
tmux new -d -s claude_srlw1 "bash tools/s1rl_watch.sh srl1"
sleep 2; tmux ls | grep claude
