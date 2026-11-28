#!/usr/bin/env bash
# Objective B end: full gate (wheel gap, posture, launch, tracking, turn, transitions, battery noise seeds 0 1 2) on
# b1d_1076 at cap 7. -> speed/gate_final_b1d_1076_c70.txt
cd $HOME/claude_stab
df -h / | tail -1; free -g | sed -n 2p
tmux kill-session -t claude_gate 2>/dev/null
tmux new -d -s claude_gate "NS='0 1 2' bash tools/gate_final.sh b1d_1076_c70 $PWD/ckpt/pkg_b1d_1076_c70/model_jit.pt"
sleep 2; tmux ls | grep claude
