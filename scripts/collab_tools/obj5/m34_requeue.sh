#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
python fix_m34_checks.py
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" m34_check100.sh $M:claude_stab/obj5/
ssh -i "$K" $M "tmux kill-session -t claude_m34c100 2>/dev/null; tmux new -d -s claude_m34c100 'bash \$HOME/claude_stab/obj5/m34_check100.sh'; tmux ls | grep claude"
