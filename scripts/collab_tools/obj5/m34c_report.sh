#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
python fail_cells.py m34c_6200 | grep -v "keys\|{'W'"
for W in 34 33; do
  python dash_cmp.py dash0 $W m34c_6200 m32c_6100 rt03b m26_6000 2>/dev/null
  python dash_cmp.py push $W m34c_6200 m32c_6100 rt03b m26_6000 2>/dev/null
  python gap_min.py $W dash0,push,brake m26_6000 rt03b m32c_6100 m34c_6200
done
python seed_gaps.py m34c_6200 dash0 34
python seed_gaps.py m34c_6200 dash0 33
python dash_cmp.py dash0 28 m34c_6200 m32c_6100 rt03b m30_6399
python trk_table.py 34,28 m34c_6200 m32c_6100 rt03b m26_6000
