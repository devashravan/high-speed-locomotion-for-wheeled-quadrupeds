#!/usr/bin/env bash
# Laptop: wait for the m30 +100 check on Mars (M30_C100_EXIT), pull its result file.
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
until ssh -i "$K" $M "grep -q M30_C100_EXIT claude_stab/obj5/m30_c100.log" 2>/dev/null; do sleep 30; done
cd "/d/inter iit/collab/obj5"
scp -q -i "$K" $M:claude_stab/obj5/zero5_m30c_6100.json .
echo M30_C100_PULLED
