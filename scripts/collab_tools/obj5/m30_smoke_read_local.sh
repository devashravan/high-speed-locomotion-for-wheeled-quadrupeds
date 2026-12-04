#!/usr/bin/env bash
# Laptop: upload and run m30_smoke_read.sh on Mars.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" m30_smoke_read.sh $M:claude_stab/obj5/
ssh -i "$K" $M "bash claude_stab/obj5/m30_smoke_read.sh"
