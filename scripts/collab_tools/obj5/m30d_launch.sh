#!/usr/bin/env bash
# Laptop: upload the diagnostic pieces and queue m30d_chain.sh in tmux on Mars.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" patch_m30d.py m30d_setup.sh m30d_chain.sh $M:claude_stab/obj5/
ssh -i "$K" $M "tmux new -d -s claude_m30d 'bash \$HOME/claude_stab/obj5/m30d_chain.sh > \$HOME/claude_stab/obj5/m30d_chain.log 2>&1'; sleep 1; tmux ls | grep claude"
