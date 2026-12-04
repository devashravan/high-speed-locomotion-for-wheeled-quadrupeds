#!/usr/bin/env bash
# Laptop: wait for X6_EXIT on Mars, then pull zero5_x6k1.json / zero5_x6k2.json.
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
until ssh -i "$K" $M "grep -q X6_EXIT claude_stab/obj5/x6.log" 2>/dev/null; do sleep 30; done
cd "/d/inter iit/collab/obj5"
for k in 1 2; do scp -q -i "$K" $M:claude_stab/obj5/zero5_x6k$k.json .; done
echo X6_PULLED
