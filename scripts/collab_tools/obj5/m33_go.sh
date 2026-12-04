#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" m33_setup.sh m33_eval.sh m33_check100.sh m33_progress.sh m33_go_remote.sh $M:claude_stab/obj5/
ssh -i "$K" $M "bash claude_stab/obj5/m33_go_remote.sh"
