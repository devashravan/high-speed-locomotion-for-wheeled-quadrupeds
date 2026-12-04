#!/usr/bin/env bash
# Laptop: start fold_delay_sweep.sh on Mars in tmux (absolute path).
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "tmux new -d -s claude_folddelay 'bash \$HOME/claude_stab/obj5/fold_delay_sweep.sh'; sleep 2; tmux ls | grep claude"
