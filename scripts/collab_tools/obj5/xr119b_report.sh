#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
python rank_any.py m26_6000 x6k3b xr119b
python fail_cells.py xr119b | grep -v "keys\|{'W'"
python cell_table.py m26_6000 x6k3b xr119b 2>&1 | grep -v "Warn\|lambda"
for W in 35 34 33; do python gap_min.py $W dash0,dash20,push,blocks10,brake m26_6000 xr119b; done
python dash_cmp.py dash0 28 xr119b x6k1 m27_6300
python trk_table.py 28 xr119b x6k3 m26_6000+m26c6_w28
