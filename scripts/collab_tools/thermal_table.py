"""Heat-relevant torque use per joint (26 Nov, Objective "derating" study). Motor heating follows torque^2 (current^2),
not the distance to the speed-dependent torque line, so this reports APPLIED torque relative to each joint's PEAK torque
(measured plateau 38.71 N m hip / thigh, 77.42 knee; wheel stall 14 N m), from evaluator timeseries (policy-rate samples
of the applied torque `tau` and joint speed `jvel`), command-on part of the run.
Per label and joint group (worst single joint of the group; seeds averaged):
  rms / peak        sqrt(mean tau^2) / peak   (compare with a continuous rating, typically 0.3-0.5 of peak for such
                                                actuators according to vendor data; xTerra's value is NOT known)
  mean |tau| / peak, p95 |tau| / peak
  >=0.5, >=0.8      share of ticks with |tau| >= 50 % / 80 % of peak
  run80 ms          longest run of consecutive ticks with |tau| >= 80 % of peak
  |w| mean / p95    joint speed (rad/s)
  on-line           share of ticks where |tau| >= 95 % of the speed-dependent motoring limit (the earlier "95 % rule" view)
Usage: thermal_table.py <label>=<glob of run dirs> [...]"""
import glob
import sys

import numpy as np

G = {"hip": [0, 4, 8, 12], "thigh": [1, 5, 9, 13], "calf": [2, 6, 10, 14], "wheel": [3, 7, 11, 15]}
PEAK = {"hip": 38.71, "thigh": 38.71, "calf": 77.42, "wheel": 14.0}
GEAR = {"hip": 1.0, "thigh": 1.0, "calf": 2.0, "wheel": 1.0}


def lim(grp, w, tau):
    """speed-dependent motoring limit for the sign of motion (legs: measured curve; wheel: DC line 14 (1 - |w| / 45))."""
    if grp == "wheel":
        return np.clip(14.0 * (1.0 - np.abs(w) / 45.0), 0.0, 14.0)
    wm = np.abs(w) * GEAR[grp]
    t = np.minimum(38.71, 53.34 - 0.9759 * wm - 0.04997 * wm * wm).clip(min=0.0)
    t = np.where(wm >= 24.33, 0.0, t) * GEAR[grp]
    motoring = (tau * w) > 0
    return np.where(motoring, t, PEAK[grp])


def run_len(mask, dt):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return 1000.0 * best * dt


print("label        group | rms/pk mean/pk p95/pk | >=0.5  >=0.8  run80 ms | |w| mean  p95 | on-line")
for arg in sys.argv[1:]:
    lab, pat = arg.split("=", 1)
    rows = {g: [] for g in G}
    for d in sorted(glob.glob(pat)):
        try:
            z = np.load(f"{d}/timeseries.npz")
        except Exception:                                     # noqa: BLE001
            continue
        on = np.abs(z["cmd_vx"]) + np.abs(z["cmd_wz"]) > 0.05
        tau, w, t = z["tau"][on], z["jvel"][on], z["t"][on]
        dt = float(np.median(np.diff(t)))
        for g, cols in G.items():
            best = None
            for c in cols:
                a = np.abs(tau[:, c]) / PEAK[g]
                L = lim(g, w[:, c], tau[:, c])
                online = float((np.abs(tau[:, c]) >= 0.95 * np.maximum(L, 1e-6)).mean())
                r = (float(np.sqrt((a ** 2).mean())), float(a.mean()), float(np.percentile(a, 95)),
                     float((a >= 0.5).mean()), float((a >= 0.8).mean()), run_len(a >= 0.8, dt),
                     float(np.abs(w[:, c]).mean()), float(np.percentile(np.abs(w[:, c]), 95)), online)
                if best is None or r[0] > best[0]:
                    best = r
            rows[g].append(best)
    for g in G:
        if not rows[g]:
            continue
        a = np.array(rows[g]).mean(0)
        print(f"{lab:12s} {g:5s} | {a[0]:5.2f}  {a[1]:5.2f}  {a[2]:5.2f}  | {100 * a[3]:5.1f}% {100 * a[4]:5.1f}% "
              f"{a[5]:6.0f}   | {a[6]:6.1f} {a[7]:5.1f} | {100 * a[8]:5.1f}%")
