#!/usr/bin/env bash
# Laptop: queue the m35 gate batteries on Mars: 6500 (+100), 6600, 6699 (final), one after another.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" m35_check.sh zero5.py $M:claude_stab/obj5/
ssh -T -i "$K" $M "tmux new -d -s claude_m35chk 'cd \$HOME/claude_stab/obj5; for it in 6500 6600 6699; do bash m35_check.sh \$it; done'; tmux ls | grep claude"
