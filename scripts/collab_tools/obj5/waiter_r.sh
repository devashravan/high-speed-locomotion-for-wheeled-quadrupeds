#!/usr/bin/env bash
# Laptop: print the rough-bias gait check (laptop) and the Mars rough-bias screen when each lands.
cd "/d/inter iit/collab/obj5"
PYV="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
echo "armed $(date +%H:%M:%S)"
until grep -q RGAIT_DONE rgait.txt 2>/dev/null; do sleep 15; done
echo "=== gait on 10 cm blocks $(date +%H:%M)"; grep -v "^done " rgait.txt
until ssh -i "$K" $M "grep -q RSCREEN_EXIT claude_stab/obj5/rscreen.log" 2>/dev/null; do sleep 45; done
for l in rs_rt3r075 rs_rt3r15 rs_rt3r25; do scp -q -i "$K" $M:claude_stab/obj5/zero5_$l.json .; done
echo "=== rough-bias screen $(date +%H:%M)"; "$PYV" s2_report.py
"$PYV" -c "
import json, numpy as np
for l in ['rs_rt3r075','rs_rt3r15','rs_rt3r25']:
    R=[r for r in json.load(open('zero5_'+l+'.json')) if 'err' not in r]
    for c in ['blocks10','blk10c4']:
        rr=[r for r in R if r['cell']==c]; ok=[r for r in rr if r['ok']]
        print(l, c, 'clean', len(ok), '/', len(rr), 'clean 100 m / time mean %.2f' % (np.mean([100.0/r['time'] for r in ok]) if ok else float('nan')), 'min gap %.0f' % min(r['gap'] for r in rr))
"
echo R_WAITER_DONE
