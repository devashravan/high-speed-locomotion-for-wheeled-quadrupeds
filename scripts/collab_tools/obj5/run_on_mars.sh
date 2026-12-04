#!/usr/bin/env bash
# Laptop: upload a script from collab/obj5 to Mars and run it there. Usage: bash run_on_mars.sh <script.sh> [args]
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
f=$1; shift
scp -q -i "$K" "$f" $M:claude_stab/obj5/
ssh -i "$K" $M "bash claude_stab/obj5/$f $*"
