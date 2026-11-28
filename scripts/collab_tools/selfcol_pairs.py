"""ChatGPT round 8b: which bodies self-collide, and is loaded training changing the unloaded stance?
Usage: selfcol_pairs.py <deva_sweep out dir> [groups=E]
Per case: self-collision pairs (steps), min clearance (m) and its pair, front / rear calf angle means (rad, deploy order
FL FR RL RR: calf = joints 2, 6, 10, 14), base height mean (m). Then the minimum clearance per group."""
import glob
import json
import os
import sys

import numpy as np

root = sys.argv[1]
groups = (sys.argv[2] if len(sys.argv) > 2 else "E").split(",")
rows = []
for g in groups:
    for d in sorted(glob.glob(os.path.join(root, g, "*"))):
        f = os.path.join(d, "metrics.json")
        if not os.path.exists(f):
            continue
        m = json.load(open(f))
        mm, c = m["metrics"], m.get("contacts", {})
        line = f"selfcol {g}:{os.path.basename(d):18s} clear {mm.get('min_clearance_m', np.nan) * 1000:+6.1f} mm " \
               f"({c.get('min_clearance_pair', '-')})"
        z = os.path.join(d, "timeseries.npz")
        if os.path.exists(z):
            t = np.load(z)
            if "jpos" in t:
                q = t["jpos"]
                line += f"  calf F {q[:, [2, 6]].mean():+.2f} R {q[:, [10, 14]].mean():+.2f}"
            if "height" in t:
                line += f"  h {t['height'].mean():.3f}"
        pairs = c.get("self_pairs", {})
        if pairs:
            line += "  SELF " + ", ".join(f"{k} x{v}" for k, v in pairs.items())
        rows.append((mm.get("min_clearance_m", np.nan), line))
for _, line in rows:
    print(line)
if rows:
    print(f"selfcol min clearance {min(r[0] for r in rows) * 1000:+.1f} mm, cases with self-contact "
          f"{sum('SELF' in r[1] for r in rows)}/{len(rows)}")
