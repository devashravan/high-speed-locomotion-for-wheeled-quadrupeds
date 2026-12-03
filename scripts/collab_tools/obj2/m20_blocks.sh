#!/usr/bin/env bash
# Training machine (autopilot): after the m20 battery, blocks 10 cm at max speed on seeds 15-50 for m18v and m20 @5033
# (the panel gave 12/12 vs 10/12: too few runs to decide). Waits for qual_m20.txt to say QUAL_DONE.
H=$HOME/claude_stab; cd $H/smooth_opt
until grep -q QUAL_DONE qual_m20.txt 2>/dev/null; do sleep 30; done
sleep 60
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh - <<'EOF'
import json
from concurrent.futures import ThreadPoolExecutor
import eval_ckpt, spanel
H = "/home/mars/claude_stab/ckpt"
pk = [("pkg_m18v_4724", H + "/pkg_m18v_4724"), ("m20_5033", H + "/pkg_m20_5033")]
jobs = [(l, p, "blocks10", s) for l, p in pk for s in range(15, 51)]
with ThreadPoolExecutor(16) as ex:
    runs = list(ex.map(spanel._run, jobs))
out = {l: [r for j, r in zip(jobs, runs) if j[0] == l] for l, p in pk}
json.dump(out, open("blocks_m20.json", "w"))
for l, rr in out.items():
    bad = [(r["seed"], "fell" if r.get("fell") else "self" if r.get("selfc") else "not done") for r in rr if not r.get("ok")]
    print(l, sum(r.get("ok", False) for r in rr), "/", len(rr), bad)
EOF
echo BLOCKS_DONE
