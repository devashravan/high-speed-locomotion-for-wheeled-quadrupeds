#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" $M:claude_stab/obj5/zero5_m34_6399.json .
python rank_any.py m26_6000 m30_6399 rt03b m34_6399
python fail_cells.py m34_6399 | grep -v "keys\|{'W'"
for W in 35 34 33; do python gap_min.py $W dash0,dash20,push,blocks10,brake m26_6000 m34_6399; done
python trk_table.py 34,28 m26_6000+m26c6_w28 m30_6399 m34_6399
python cell_table.py m26_6000 m30_6399 m34_6399 2>&1 | grep -v "Warn\|lambda"
