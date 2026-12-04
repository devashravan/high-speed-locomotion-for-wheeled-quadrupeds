#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
for it in $*; do scp -q -i "$K" $M:claude_stab/obj5/zero5_m30_$it.json . ; done
L=""; for it in $*; do L="$L m30_$it"; done
python rank_any.py m26_6000 m27_6300 x6k3b $L
for it in $*; do python fail_cells.py m30_$it | grep -v "keys\|{'W'"; done
for W in 35 34 33; do python gap_min.py $W dash0,dash20,push,blocks10,brake m26_6000 $L; done
python trk_table.py 34,28 m26_6000+m26c6_w28 x6k3+x6k3b $L
python cell_table.py m26_6000 $L 2>&1 | grep -v "Warn\|lambda"
