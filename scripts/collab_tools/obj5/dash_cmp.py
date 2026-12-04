"""Compare per-cell means (selfc count, time, peak, leg_sat, wheel_sat, w_peak, w_over, gap) between zero5 files.
Usage: python dash_cmp.py cell W label [label ...]   (label = zero5_<label>.json)"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
cell, W = sys.argv[1], int(sys.argv[2])
ks = ["time", "peak", "leg_sat", "wheel_sat", "w_mean", "w_peak", "w_over", "gap", "power"]
print(f"{cell} W{W}: label        n selfc fell | " + " ".join(f"{k:>9s}" for k in ks))
for a in sys.argv[3:]:
    p = os.path.join(HERE, f"zero5_{a}.json")
    if not os.path.exists(p):
        print("  missing", a); continue
    R = [r for r in json.load(open(p)) if "err" not in r and r["cell"] == cell and r["W"] == W]
    if not R:
        print(f"  {a:14s} none"); continue
    v = lambda k: np.nanmean([r[k] for r in R if k in r and r[k] is not None])
    print(f"  {a:14s} {len(R):3d} {sum(r['selfc'] for r in R):5d} {sum(r['fell'] for r in R):4d} | "
          + " ".join(f"{v(k):9.3f}" for k in ks))
