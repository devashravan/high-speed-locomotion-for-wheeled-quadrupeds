#!/usr/bin/env bash
# Laptop: m30 +100 check vs m26 @6000 / X6 k3 / T6 / m29 @6100.
cd "/d/inter iit/collab/obj5"
python fail_cells.py m30c_6100 | grep -v "keys\|{'W'"
for W in 34 33; do
  for c in dash0 push brake; do python dash_cmp.py $c $W m30c_6100 m26_6000 x6k3b m29_6100 2>/dev/null; done
done
python dash_cmp.py dash0 28 m30c_6100 x6k1 m27_6300 m29_6100
python trk_table.py 34,28 m30c_6100 x6k3+x6k3b m26_6000+m26c6_w28+m26c6_w33 m29_6100
