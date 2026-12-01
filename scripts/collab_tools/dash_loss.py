"""Laptop (1 Dec): where the 100 m time goes, from evaluator dash runs WITH timeseries (launch_prof.py out folders).
Reference = the run's own held speed (median vx over the last 50 m). Lost time = actual time - distance / held.
Split by the trunk speed band the robot was in when the time was lost: lost_dt = dt x (1 - vx / held).
Also: time from the command to 95 % of held, the share of the dash below 95 % of held after that point (dips in the
cruise), and the cruise sway (std of vx in the last 50 m).
Usage: python dash_loss.py <label>=<glob of run folders> [...]
"""
import glob
import json
import os
import sys

import numpy as np

BANDS = [0, 1, 2, 3, 4, 5, 5.5, 6, 99]
print("time lost against the run's own held speed (s), by trunk-speed band; mean over runs")
print(f"{'label':10s} n | held  100m  ideal | lost total | " + " ".join(f"{BANDS[i]}-{BANDS[i+1] if BANDS[i+1] < 99 else '+'}".rjust(6) for i in range(len(BANDS) - 1))
      + " | t95  cruise<95% sway")
for arg in sys.argv[1:]:
    lab, pat = arg.split("=", 1)
    rows = []
    for d in sorted(glob.glob(pat)):
        f = glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)
        if not f:
            continue
        z = np.load(f[0])
        t, vx, pr, cmd = z["t"], z["vx"], z["progress"], z["cmd_vx"]
        k0 = int(np.argmax(cmd > 0.1))
        t, vx, pr = t[k0:] - t[k0], vx[k0:], pr[k0:] - pr[k0]
        kend = int(np.argmax(pr >= 100)) if (pr >= 100).any() else len(pr) - 1
        t, vx, pr = t[:kend + 1], vx[:kend + 1], pr[:kend + 1]
        dt = np.diff(t, prepend=t[0])
        late = pr >= 50
        held = float(np.median(vx[late]))
        lost = dt * (1 - vx / held)
        band = [float(lost[(vx >= BANDS[i]) & (vx < BANDS[i + 1])].sum()) for i in range(len(BANDS) - 1)]
        k95 = int(np.argmax(vx >= 0.95 * held))
        after = np.arange(len(vx)) > k95
        rows.append((held, float(t[-1]), 100 / held, float(lost.sum()), band, float(t[k95]),
                     float(dt[after & (vx < 0.95 * held)].sum()), float(vx[late].std())))
    if not rows:
        print(f"{lab:10s} no runs")
        continue
    a = lambda i: np.mean([r[i] for r in rows])
    b = np.mean([r[4] for r in rows], axis=0)
    print(f"{lab:10s} {len(rows)} | {a(0):.3f} {a(1):5.2f} {a(2):5.2f} | {a(3):10.2f} | " + " ".join(f"{x:6.2f}" for x in b)
          + f" | {a(5):4.2f} {a(6):6.2f}   {a(7):.3f}")
