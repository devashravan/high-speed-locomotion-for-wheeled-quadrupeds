#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
python fail_cells.py m31c_6100 | grep -v "keys\|{'W'"
for W in 34 33; do
  for c in dash0 push brake; do python dash_cmp.py $c $W m31c_6100 m26_6000 rt03b m30c_6100 2>/dev/null; done
  python gap_min.py $W dash0,push,brake m26_6000 rt03b m31c_6100 m30c_6100
done
python dash_cmp.py dash0 28 m31c_6100 rt03b m30c_6100
python gap_min.py 28 dash0 rt03b m31c_6100 m30c_6100
python trk_table.py 34,28 m31c_6100 rt03b m30c_6100 m26_6000
