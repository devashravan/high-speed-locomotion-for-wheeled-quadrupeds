#!/usr/bin/env bash
# Laptop: copy X6 packages + screen script to Mars (no launch).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_x6k1 claude_stab/ckpt/pkg_x6k2"
for k in 1 2; do scp -q -i "$K" pk/x6k$k/final.pt pk/x6k$k/deploy.yaml $M:claude_stab/ckpt/pkg_x6k$k/; done
scp -q -i "$K" x6_screen.sh x6teach.py $M:claude_stab/obj5/
ssh -i "$K" $M "ls -la claude_stab/ckpt/pkg_x6k1 claude_stab/ckpt/pkg_x6k2 | grep final; grep -a 'start\|EXIT' claude_stab/obj5/foldsrc.log"
