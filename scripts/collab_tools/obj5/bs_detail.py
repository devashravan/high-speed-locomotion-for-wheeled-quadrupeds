"""Blocks / slope details per seed for zero5 files: blocks10 failures (seed, selfc, fell, done, gap, time) and slope15 /
slope25 uphill speed per W. Usage: python bs_detail.py label [label ...]"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
for a in sys.argv[1:]:
    R = [r for r in json.load(open(os.path.join(H, f"zero5_{a}.json"))) if "err" not in r]
    print(f"== {a}")
    for W in (35, 34, 33):
        b = sorted([r for r in R if r["cell"] == "blocks10" and r["W"] == W], key=lambda r: r["seed"])
        bad = [f"s{r['seed']}:{'SC' if r['selfc'] else ''}{'F' if r['fell'] else ''}{'' if r['done'] else 'U'} gap {r['gap']:.0f}"
               for r in b if not r["ok"]]
        s15 = [r.get("up", np.nan) for r in R if r["cell"] == "slope15" and r["W"] == W]
        s25 = [r.get("up", np.nan) for r in R if r["cell"] == "slope25" and r["W"] == W]
        print(f"   W{W}: blocks fails {len(bad)}/12 {bad} | slope15 up {np.nanmean(s15):.2f} (min {np.nanmin(s15):.2f})"
              f" slope25 up {np.nanmean(s25):.2f}")
