"""Probe P1 summary. Usage: c1p_sum.py <label> [...]  (reads ~/claude_stab/speed/c1p_<label>/)
Per label x case (c0 / cFL loaded, none unloaded): ok = completed, no fall / self / body contact; on s0-2 and s3-8;
the verdicts per seed (o ok, F fell, S self, B body, D dnf) and the mean distance reached (m)."""
import json
import os
import sys

import numpy as np

H = os.path.expanduser("~/claude_stab")


def verdict(me):
    if me is None:
        return "?", float("nan")
    d = float(me.get("progress_m") or me.get("distance_m") or me.get("progress") or float("nan"))
    if me.get("fell"):
        return "F", d
    if me.get("self_collision"):
        return "S", d
    if me.get("body_contact"):
        return "B", d
    return ("o" if me.get("completed") else "D"), d


for lab in sys.argv[1:]:
    o = f"{H}/speed/c1p_{lab}"
    print(f"=== {lab}")
    for case, part, seeds in (("c0", "P", range(9)), ("cFL", "P", range(9)), ("none", "N", range(3))):
        vs, ds = [], []
        for s in seeds:
            p = f"{o}/{part}__{case}__bars__s{s}"
            try:
                me = json.load(open(f"{p}/metrics.json"))["metrics"]
            except Exception:                                           # noqa: BLE001
                me = None
            v, dist = verdict(me)
            try:
                dist = float(np.load(f"{p}/timeseries.npz")["progress"][-1])
            except Exception:                                           # noqa: BLE001
                pass
            vs.append(v)
            ds.append(dist)
        a, b = vs[:3], vs[3:]
        print(f"  {case:5s} s0-2 {a.count('o')}/3  s3-8 {b.count('o')}/{len(b)}  [{''.join(vs)}]  "
              f"dist {sum(x for x in ds if x == x) / max(sum(1 for x in ds if x == x), 1):5.1f} m")
print("C1PSUM_DONE")
