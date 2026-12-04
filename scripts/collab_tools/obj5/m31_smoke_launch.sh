#!/usr/bin/env bash
# Laptop: m31 smoke on Mars (start m26 @6000, teacher rt03, provisional floors), output to collab/obj5/m31_smoke.txt.
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "bash claude_stab/obj5/m31_setup.sh smoke checkpoints/m26/model_6000.pt \$HOME/claude_stab/obj5/pk/rt03/final.pt '0.290,0.270,0.250,0.210,0.210,0.02,2.0' 400 2>&1 | tail -45"
