#!/usr/bin/env bash
# YS2 (26 Nov): stepping-turn distillation with teacher-driven yaw samples only, beta held >= 0.25.
cd $HOME/claude_stab
tmux kill-session -t claude_ysafter 2>/dev/null
tmux kill-session -t claude_ychain 2>/dev/null
tmux kill-session -t claude_ywatch 2>/dev/null
tmux new -d -s claude_ys2 "XT_ST_YAWDRV=teacher XT_W2A_BETA=1.0:10,0.5:20,0.25:30 bash tools/ys_run.sh ys2"
tmux new -d -s claude_ywatch "bash tools/y_watch.sh"
sleep 2; tmux ls | grep claude
