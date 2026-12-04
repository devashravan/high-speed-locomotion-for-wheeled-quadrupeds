#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
python fail_cells.py m33c_6100 | grep -v "keys\|{'W'"
for W in 34 33; do
  python dash_cmp.py dash0 $W m33c_6100 m32c_6100 rt03b m26_6000 2>/dev/null
  python dash_cmp.py push $W m33c_6100 m32c_6100 rt03b m26_6000 2>/dev/null
  python gap_min.py $W dash0,push,brake m26_6000 rt03b m32c_6100 m33c_6100
done
python seed_gaps.py m33c_6100 dash0 34
python seed_gaps.py m33c_6100 dash0 33
python dash_cmp.py dash0 28 m33c_6100 m32c_6100 rt03b
python trk_table.py 34,28 m33c_6100 m32c_6100 rt03b
