#!/usr/bin/env bash
# S-RL2 (26 Nov): S-RL1 (no cap) + sprint-lane reward rebalance: lin_vel_z / action_rate / joint_torque_rate /
# smoothness / soft_landing x0.3 on sprint samples, sharper speed term 2 exp(-((vx - v_cmd)/0.6)^2). Audit stats on.
cd $HOME/claude_stab
tmux new -d -s claude_srl2 "XT_S_AUDIT=1 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 XT_S_RELAX=0.3 XT_S_WSPD=2.0 bash tools/s1rl_run.sh 210 4096 srl2"
tmux new -d -s claude_srlw2 "bash tools/s1rl_watch.sh srl2"
sleep 2; tmux ls | grep claude
