#!/usr/bin/env bash
# Laptop: pull m30 @6100 (the +100 check package) to pk/m30_6100.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
mkdir -p pk/m30_6100
scp -q -i "$K" $M:claude_stab/ckpt/pkg_m30c_6100/final.pt pk/m30_6100/
cp pk/m26/deploy.yaml pk/m30_6100/
ls -la pk/m30_6100
