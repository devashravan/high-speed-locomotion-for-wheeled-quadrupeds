#!/usr/bin/env bash
# Laptop: start x6_screen.sh on Mars in tmux claude_x6 (after the fold-source screen ended).
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "grep -q FOLDSRC_EXIT claude_stab/obj5/foldsrc.log && tmux new -d -s claude_x6 'bash claude_stab/obj5/x6_screen.sh'; sleep 3; cat claude_stab/obj5/x6.log; df -Pm / | tail -1"
