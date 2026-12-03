#!/usr/bin/env bash
# Training machine (autopilot): after the m20b battery, flat 100 m dashes at 0 / 20 ms on seeds 15-50 for m18v and
# m20b (m20b had one flat-dash self-contact in 12 seeds; the team lead's rule: no failures on easy cases m18v passes).
H=$HOME/claude_stab; cd $H/smooth_opt
until grep -q M20B_EVAL_EXIT evalck_m20b.log 2>/dev/null; do sleep 30; done
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh - > dash_m20b.log 2>&1 <<'EOF'
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
C = "/home/mars/claude_stab/ckpt"
pk = [("pkg_m18v_4724", C + "/pkg_m18v_4724"), ("m20b_5033", C + "/pkg_m20b_5033")]
jobs = [(l, p, c, s) for l, p in pk for c in ("dash0", "dash20") for s in range(15, 51)]
with ThreadPoolExecutor(16) as ex:
    runs = list(ex.map(spanel._run, jobs))
out = {l: [r for j, r in zip(jobs, runs) if j[0] == l] for l, p in pk}
json.dump(out, open("dash_m20b.json", "w"))
for c in ("dash0", "dash20"):
    for l, rr in out.items():
        x = [r for r in rr if r["cell"] == c]
        print("DASH", c, l, "ok", sum(r.get("ok", False) for r in x), "/", len(x), "self", sum(r.get("selfc", False) for r in x),
              "peak", round(float(np.mean([r["peak"] for r in x])), 3), "time", round(float(np.nanmean([r["time"] for r in x])), 3))
EOF
echo DASH_DONE >> dash_m20b.log
