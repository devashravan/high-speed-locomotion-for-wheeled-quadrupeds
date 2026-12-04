"""Failures per cell and W for zero5 result files, plus example self-contact records.
Usage: python fail_cells.py label [label ...]"""
import json, os, sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
for a in sys.argv[1:]:
    R = [r for r in json.load(open(os.path.join(HERE, f"zero5_{a}.json"))) if "err" not in r]
    n = Counter((r["cell"], r["W"]) for r in R)
    bad = defaultdict(lambda: [0, 0, 0])
    for r in R:
        if not r["ok"]:
            k = (r["cell"], r["W"])
            bad[k][0 if r["selfc"] else (1 if r["fell"] else 2)] += 1
    print(a, "cells:", len(set(c for c, _ in n)), "runs:", len(R))
    for k in sorted(bad):
        print(f"   {k[0]:10s} W{k[1]:<3d} n={n[k]:3d} selfc={bad[k][0]:3d} fell={bad[k][1]:3d} other={bad[k][2]:3d}")
    sc = [r for r in R if r["selfc"]]
    if sc:
        print("   keys:", sorted(sc[0].keys()))
        for r in sc[:4]:
            print("   ", {k: v for k, v in r.items() if not isinstance(v, (list, dict)) or k in ("pairs", "selfc_pairs")})
