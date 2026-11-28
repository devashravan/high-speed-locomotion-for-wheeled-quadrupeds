"""Per-seed speed of every label's runs of a case, side by side (Codex 139: paired, unrounded deltas against ref_1076).
Per run: peak = leaderboard max vx (metrics vx_peak); mean = mean vx from 3 s after the start to the end; low = the
slowest 1-second average in that window (a brief slow-down shows here even when the mean hides it); verdict.
Usage: m1_peak.py <root with <label>/<case>__s<seed>/> [case prefix ...]  (default: every unloaded case)"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

root = sys.argv[1]
want = sys.argv[2:] or ["F__none", "N__none"]
REF = "ref_1076"
tab = defaultdict(dict)
for p in sorted(glob.glob(f"{root}/*/*__s*/metrics.json")):
    d = os.path.dirname(p)
    lab, name = os.path.basename(os.path.dirname(d)), os.path.basename(d)
    if not any(name.startswith(w) for w in want) or not os.path.exists(f"{d}/timeseries.npz"):
        continue
    me = json.load(open(p))["metrics"]
    z = np.load(f"{d}/timeseries.npz")
    t, vx = z["t"], z["vx"]
    sel = t >= t[0] + 3.0
    mean = low = float("nan")
    if sel.sum() > 60:
        v = vx[sel]
        mean = float(v.mean())
        low = float(np.convolve(v, np.ones(50) / 50, mode="valid").min())
    v = "fell" if me.get("fell") else "self" if me.get("self_collision") else "body" if me.get("body_contact") else \
        "ok" if me.get("completed") else "dnf"
    pk = me.get("vx_peak")
    tab[name][lab] = (float(pk) if pk is not None else float("nan"), mean, low, v)
labs = sorted({l for r in tab.values() for l in r})
print("columns per label: peak / mean / slowest 1 s (m/s), verdict; then delta of peak, mean, low against ref_1076 on the SAME seed")
for name in sorted(tab):
    print(name)
    ref = tab[name].get(REF)
    for l in labs:
        if l not in tab[name]:
            continue
        pk, mn, lo, v = tab[name][l]
        line = f"    {l:22s} {pk:7.4f} / {mn:6.3f} / {lo:6.3f} {v:>5s}"
        if ref and l != REF:
            line += f"   d_peak {pk - ref[0]:+7.4f}  d_mean {mn - ref[1]:+6.3f}  d_low {lo - ref[2]:+6.3f}"
            if not np.isfinite(pk) or pk < ref[0]:
                line += "   <-- peak below 1076 on this seed" if name.startswith("F__none__flat__") else ""
        print(line)
print("PEAK_DONE")
