"""Peak-speed table (26 Nov) from the stop-check dash runs (speed/stops, derating off, 6 noise seeds each):
evaluator vx_peak (instantaneous trunk = leaderboard max vx), best 1 s mean, vx_held, 100 m time; dash0 / dash10."""
import glob
import json
import os

import numpy as np

S = os.path.expanduser("~/claude_stab/speed/stops")
LABS = ["ys3_620", "clone718", "tqwa750", "rtpd960", "tqh1_925", "tqf769", "robust3"]
print("label      case   | peak mean  peak max | best 1 s | held  | 100 m")
for lab in LABS:
    for case in ("dash0", "dash10"):
        r = []
        for d in sorted(glob.glob(f"{S}/{lab}_{case}_d0_s*")):
            m = json.load(open(f"{d}/metrics.json"))["metrics"]
            z = np.load(f"{d}/timeseries.npz")
            vx, t = z["vx"], z["t"]
            n = max(1, int(round(1.0 / np.median(np.diff(t)))))
            b1 = float(np.convolve(vx, np.ones(n) / n, "valid").max())
            r.append((float(m["vx_peak"]), b1, float(m["vx_held"]), float(m.get("dash_time_s") or np.nan)))
        a = np.array(r)
        print(f"{lab:10s} {case:6s} | {a[:, 0].mean():5.2f}     {a[:, 0].max():5.2f}   | {a[:, 1].mean():5.2f}    | "
              f"{a[:, 2].mean():5.2f} | {a[:, 3].mean():6.2f}")
