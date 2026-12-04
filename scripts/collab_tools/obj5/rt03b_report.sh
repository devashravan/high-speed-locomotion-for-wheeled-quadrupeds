#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
python rank_any.py m26_6000 m30_6399 xr119b rt03b
python fail_cells.py rt03b | grep -v "keys\|{'W'"
for W in 35 34 33; do python gap_min.py $W dash0,dash20,push,blocks10,brake m26_6000 m30_6399 rt03b; done
python gap_min.py 34 dash10 fdm26 rt03b
python trk_table.py 34,28 m26_6000+m26c6_w28 m30_6399 rt03b
python cell_table.py m26_6000 m30_6399 rt03b 2>&1 | grep -v "Warn\|lambda"
