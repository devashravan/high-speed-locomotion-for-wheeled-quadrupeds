#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
for it in 6200 6300; do scp -q -i "$K" $M:claude_stab/obj5/zero5_m34_$it.json . ; done
python rank_any.py m26_6000 m34_6200 m34_6300 m34_6399
for W in 34 33; do python gap_min.py $W dash0,push,blocks10,brake m26_6000 m34_6200 m34_6300 m34_6399; done
