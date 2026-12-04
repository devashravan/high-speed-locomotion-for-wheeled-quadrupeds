"""Partial zero5 results straight from z5_runs/<label>/*/res.json (before the batch writes its json).
Usage: python z5_partial.py label [label ...]"""
import glob, json, os, sys
from collections import defaultdict

import numpy as np

B = r"D:\inter iit\collab\obj5\z5_runs"
for lab in sys.argv[1:]:
    rows = defaultdict(list)
    for f in glob.glob(os.path.join(B, lab, "*", "res.json")):
        r = json.load(open(f))
        if "err" in r:
            continue
        rows[(r["cell"], r["W"])].append(r)
    print(f"== {lab}")
    for (cell, W), rs in sorted(rows.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        fails = sum(not r["ok"] for r in rs)
        m = lambda k: np.nanmean([r.get(k, np.nan) for r in rs])
        if cell.startswith("dash"):
            print(f"  {cell} W {W}: n {len(rs)} fails {fails} | peak {m('peak'):.3f} 100m {m('time'):.2f} t20 {m('t20'):.2f} "
                  f"| wheel above W {100 * m('w_over'):.0f} % gap {min(r['gap'] for r in rs):.0f}")
        else:
            print(f"  {cell} W {W}: n {len(rs)} fails {fails} | mean speed {m('vmean'):.2f}")
