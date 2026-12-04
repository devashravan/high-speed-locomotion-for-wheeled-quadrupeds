#!/usr/bin/env bash
# Laptop: copy T5 (W 34 package) to Mars and start fold_src_screen.sh in tmux claude_foldsrc.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_t5w34"
scp -q -i "$K" pk/t5_w34/final.pt pk/t5_w34/deploy.yaml $M:claude_stab/ckpt/pkg_t5w34/
scp -q -i "$K" fold_src_screen.sh $M:claude_stab/obj5/
ssh -i "$K" $M "ls claude_stab/ckpt/pkg_t5w34 claude_stab/ckpt/pkg_w5_g1 claude_stab/ckpt/pkg_m22; tmux new -d -s claude_foldsrc 'bash claude_stab/obj5/fold_src_screen.sh'; sleep 3; cat claude_stab/obj5/foldsrc.log"
