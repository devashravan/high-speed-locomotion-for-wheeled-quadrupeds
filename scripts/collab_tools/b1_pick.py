"""Per-seed peaks at each delay for candidate checkpoints (speed/b1_ft/<label>_l<lat>_p0_s*): the leaderboard number is
the trunk peak, so the LOWEST seed matters. Usage: b1_pick.py <label> [...]"""
import glob
import json
import os
import sys

import numpy as np

D = os.path.expanduser("~/claude_stab/speed/b1_ft")
print("label      lat | peak mean  min   max  | held mean min  | self-col runs | contact time % | roll RMS")
for lab in sys.argv[1:]:
    for lat in (0, 10, 20, 30):
        pk, hd, sc, sct, rr = [], [], 0, [], []
        for p in sorted(glob.glob(f"{D}/{lab}_l{lat}_p0_s*")):
            try:
                m = json.load(open(f"{p}/metrics.json"))["metrics"]; z = np.load(f"{p}/timeseries.npz")
            except Exception:                                  # noqa: BLE001
                continue
            pk.append(float(m["vx_peak"])); hd.append(float(m["vx_held"])); sc += bool(m.get("self_collision"))
            sct.append(100.0 * float((z["self_contacts"] > 0).mean()))
            roll = np.degrees(z["roll"]); st = z["vx"] >= 0.9 * hd[-1]
            rr.append(float(np.sqrt(np.mean((roll[st] - roll[st].mean()) ** 2))))
        if pk:
            print(f"{lab:10s} {lat:3d} | {np.mean(pk):6.3f} {np.min(pk):6.3f} {np.max(pk):6.3f} | {np.mean(hd):5.2f} {np.min(hd):5.2f} | "
                  f"{sc}/{len(pk)}           | {np.mean(sct):6.3f}         | {np.mean(rr):5.2f}")
