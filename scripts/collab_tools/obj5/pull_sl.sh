#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "ls -la claude_stab/obj5/zero5_sl_* 2>&1; tail -3 claude_stab/obj5/slscreen.log"
for a in sl_rt3x sl_rt3s35 sl_rt3s25; do scp -q -i "$K" $M:claude_stab/obj5/zero5_$a.json . && echo "got $a"; done
python bs_detail.py m26_6000 m34_6399 sl_rt3x sl_rt3s35 sl_rt3s25 2>&1 | grep -v Warn
for W in 34 33; do python dash_cmp.py dash0 $W m26_6000 sl_rt3x sl_rt3s35 sl_rt3s25 2>/dev/null; python gap_min.py $W dash0,push,blocks10 m26_6000 sl_rt3x sl_rt3s35 sl_rt3s25; done
