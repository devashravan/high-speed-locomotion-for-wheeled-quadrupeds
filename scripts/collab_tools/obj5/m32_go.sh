#!/usr/bin/env bash
# Laptop: upload the m32 pieces and run m32_go_remote.sh on Mars.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" patch_m32.py m32_setup.sh m32_eval.sh m32_check100.sh m32_go_remote.sh $M:claude_stab/obj5/
ssh -i "$K" $M "bash claude_stab/obj5/m32_go_remote.sh"
