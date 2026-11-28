"""Per-seed peak / held from an s0_eval output folder: mean, min, max of vx_peak over the noise seeds (Codex 110: the
6.15 line must hold on every seed, at full precision). Usage: peak_seeds.py <s0_dir> <label> [...]"""
import glob
import json
import sys

import numpy as np

print("label        | peak mean   min    max  | held mean  min  | 100 m mean  | n")
for lab in sys.argv[2:]:
    pk, hd, tm = [], [], []
    for d in sorted(glob.glob(f"{sys.argv[1]}/{lab}_s[0-9]*")):
        try:
            m = json.load(open(f"{d}/metrics.json"))["metrics"]
        except Exception:                                   # noqa: BLE001
            continue
        pk.append(float(m["vx_peak"])); hd.append(float(m["vx_held"])); tm.append(float(m.get("dash_time_s") or np.nan))
    if pk:
        print(f"{lab:12s} | {np.mean(pk):6.3f}  {np.min(pk):6.3f} {np.max(pk):6.3f} | {np.mean(hd):6.3f} {np.min(hd):6.3f} | "
              f"{np.nanmean(tm):7.2f}     | {len(pk)}")
