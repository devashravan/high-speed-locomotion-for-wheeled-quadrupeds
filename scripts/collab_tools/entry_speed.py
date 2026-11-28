"""ChatGPT round 8: actual speed entering the rough, not the command. arm8_gate uneven cases: 20 m run-up, then the course.
Usage: entry_speed.py <gate dir> [runup_m=20]
Per payload group (bare / payC / payF): mean vx over the last 3 m before the rough (17-20 m), vx at 20 m, min vx in the
first 5 m of rough, falls, and for falls the x where pitch first passed 20 deg and the vx 1 s before that."""
import glob
import json
import os
import sys

import numpy as np

root = sys.argv[1]
runup = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
groups = {}
for d in sorted(glob.glob(os.path.join(root, "*_uneven_s*"))):
    if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "timeseries.npz")):
        continue
    z = np.load(os.path.join(d, "timeseries.npz"))
    m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    t, x, vx, pitch = z["t"], z["px"] - z["px"][0], z["vx"], np.degrees(z["pitch"])
    pre = (x >= runup - 3) & (x < runup)
    at = int(np.searchsorted(x, runup)) if x.max() >= runup else len(x) - 1
    first = (x >= runup) & (x < runup + 5)
    row = {"pre": float(vx[pre].mean()) if pre.any() else np.nan, "at": float(vx[min(at, len(vx) - 1)]),
           "min5": float(vx[first].min()) if first.any() else np.nan, "fell": bool(m.get("fell"))}
    if row["fell"]:
        below = np.flatnonzero(np.abs(pitch) <= 20)          # the final divergence: last time |pitch| was still <= 20 deg
        i = min(int(below[-1]) + 1, len(t) - 1) if below.size else 0
        j = int(np.searchsorted(t, t[i] - 1.0))
        row["tip_x"], row["v_1s"] = float(x[i]), float(vx[j])
    groups.setdefault(os.path.basename(d).split("_")[0], []).append(row)
for g, rows in groups.items():
    f = [r for r in rows if r["fell"]]
    line = (f"entry {g:12s} n={len(rows):2d} v(17-20m) {np.nanmean([r['pre'] for r in rows]):.2f}  v@20m "
            f"{np.nanmean([r['at'] for r in rows]):.2f}  min v(20-25m) {np.nanmean([r['min5'] for r in rows]):.2f}  "
            f"falls {len(f)}")
    if f:
        line += f"  tip x {np.mean([r['tip_x'] for r in f]):.1f} m, v 1 s before tip {np.mean([r['v_1s'] for r in f]):.2f}"
    print(line)
