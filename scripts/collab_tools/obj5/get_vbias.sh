#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
mkdir -p slope_tools
scp -q -i "$K" $M:claude_stab/m16p/checkpoints/teachers/vbias.py slope_tools/vbias.py
ssh -i "$K" $M "ls claude_stab/slope_opt/ | head -30; ls -la claude_stab/m16p/checkpoints/teachers/ | grep -i slope"
wc -l slope_tools/vbias.py
