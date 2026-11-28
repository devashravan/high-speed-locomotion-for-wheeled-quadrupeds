"""Air-time table (26 Nov) from the stop-check dash runs (speed/stops, derating off, 6 seeds each). Steady part =
ticks with vx >= 0.9 x held. All-wheel flight = share of steady ticks with ground force (grf_total) < THR N.
Also the share of the WHOLE run (launch included). Peak vx first (leaderboard metric)."""
import glob
import json
import os
import sys

import numpy as np

S = os.path.expanduser("~/claude_stab/speed/stops")
LABS = ["ys3_620", "clone718", "tqwa750", "rtpd960", "tqh1_925", "tqf769", "robust3"] + sys.argv[1:]
THR = 5.0
print("label      case   | peak  held  | flight steady  flight whole run | grf p50 N")
for lab in LABS:
    for case in ("dash0", "dash10"):
        r = []
        for d in sorted(glob.glob(f"{S}/{lab}_{case}_d0_s*")):
            m = json.load(open(f"{d}/metrics.json"))["metrics"]
            z = np.load(f"{d}/timeseries.npz")
            vx, g = z["vx"], z["grf_total"]
            held = float(m["vx_held"])
            st = vx >= 0.9 * held
            on = np.abs(z["cmd_vx"]) > 0.1
            r.append((float(m["vx_peak"]), held, float((g[st] < THR).mean()), float((g[on] < THR).mean()),
                      float(np.median(g[st]))))
        if not r:
            continue
        a = np.array(r).mean(0)
        print(f"{lab:10s} {case:6s} | {a[0]:5.2f} {a[1]:5.2f} | {100 * a[2]:5.1f} %        {100 * a[3]:5.1f} %"
              f"           | {a[4]:6.0f}")
