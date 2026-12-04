"""Per-cell summary at W 35 / 34 / 33 for zero5 files: fails, self-contacts, mean time (s, where finished), mean peak,
mean v_mean, slope 'up' if present. Usage: python cell_table.py label [label ...]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
labs = sys.argv[1:]
data = {a: [r for r in json.load(open(os.path.join(HERE, f"zero5_{a}.json"))) if "err" not in r and r["W"] in (33, 34, 35)]
        for a in labs}
cells = sorted({r["cell"] for a in labs for r in data[a]})
print(f"{'cell':10s} " + " | ".join(f"{a:>30s}" for a in labs))
print(f"{'':10s} " + " | ".join(f"{'fail sc  time   peak  vmean  up':>30s}" for _ in labs))
for c in cells:
    row = []
    for a in labs:
        R = [r for r in data[a] if r["cell"] == c]
        if not R:
            row.append(f"{'-':>30s}"); continue
        f = sum(not r["ok"] for r in R); sc = sum(r["selfc"] for r in R)
        m = lambda k: np.nanmean([r[k] for r in R if r.get(k) is not None]) if any(r.get(k) is not None for r in R) else float("nan")
        row.append(f"{f:4d} {sc:2d} {m('time'):6.2f} {m('peak'):6.3f} {m('v_mean'):6.2f} {m('up'):5.2f}")
    print(f"{c:10s} " + " | ".join(row))
