#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
PYV="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
echo "armed $(date +%H:%M:%S)"
until ssh -i "$K" $M "grep -q R2SCREEN_EXIT claude_stab/obj5/r2screen.log" 2>/dev/null; do sleep 45; done
for l in rs_rt3r40 rs_rt3r60 rs_rt3r25; do scp -q -i "$K" $M:claude_stab/obj5/zero5_$l.json .; done
echo "=== stronger rough bias $(date +%H:%M)"; "$PYV" s2_report.py | grep -v "rt3d"
"$PYV" -c "
import json, numpy as np
for l in ['rs_rt3r25','rs_rt3r40','rs_rt3r60']:
    R=[r for r in json.load(open('zero5_'+l+'.json')) if 'err' not in r]
    out=[]
    for c in ['un2c7','un6c7','pl10','pl10u4','blocks10']:
        rr=[r for r in R if r['cell']==c]; ok=[r for r in rr if r['ok']]
        if rr: out.append('%s %.2f (%d/%d clean, gap %.0f)' % (c, np.mean([r['v_mean'] for r in rr]), len(ok), len(rr), min(r['gap'] for r in rr)))
    print(l, ' | '.join(out))
"
echo R2_WAITER_DONE
