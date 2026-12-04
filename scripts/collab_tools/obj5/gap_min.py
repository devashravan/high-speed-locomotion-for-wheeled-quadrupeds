"""Wheel gap per cell: min / 5th percentile / mean of the per-run minimum wheel gap (mm), for zero5 files.
Usage: python gap_min.py W cells(comma) label [label ...]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
W = int(sys.argv[1]); cells = sys.argv[2].split(",")
for a in sys.argv[3:]:
    R = [r for r in json.load(open(os.path.join(HERE, f"zero5_{a}.json"))) if "err" not in r and r["W"] == W]
    row = []
    for c in cells:
        g = np.array([r["gap"] for r in R if r["cell"] == c and np.isfinite(r["gap"])])
        row.append(f"{c}: n {len(g):2d} min {g.min():5.1f} p5 {np.percentile(g, 5):5.1f} mean {g.mean():5.1f}" if len(g) else f"{c}: -")
    print(f"{a:16s} W{W} | " + " | ".join(row))
