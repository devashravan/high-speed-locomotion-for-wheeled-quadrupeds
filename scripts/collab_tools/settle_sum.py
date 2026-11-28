"""Summarise evaluator stand-then-launch runs (arm 17 gates, ChatGPT round 11b).
Usage: settle_sum.py <dir with *_s<settle>_c<cmd> case dirs>
Per run: during the settle (zero command): mean |vx|, max |pitch|, displacement; at onset: pitch, vx; peak pitch in the 3 s
after onset; fell. Targets (internal): |vx| <= 0.05 m/s, |pitch| <= 5 deg, displacement over 3 s <= 0.15 m, peak <= 25 deg."""
import glob
import json
import os
import sys

import numpy as np

for d in sorted(glob.glob(os.path.join(sys.argv[1], "*_c*"))):
    if not os.path.isdir(d):
        continue
    m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    z = np.load(os.path.join(d, "timeseries.npz"))
    t, vx, pitch = z["t"], z["vx"], np.degrees(z["pitch"])
    s = int(np.argmax(z["cmd_vx"] > 0.05))
    pre = np.arange(len(t)) < s
    disp = float(np.hypot(z["px"][s] - z["px"][0], z["py"][s] - z["py"][0]))
    w = (t >= t[s]) & (t < t[s] + 3)
    stand = (f"stand |vx| {np.abs(vx[pre]).mean():.2f} |pitch|max {np.abs(pitch[pre]).max():4.1f} disp {disp:.2f} m"
             if pre.sum() > 5 else "stand -")
    print(f"launch {os.path.basename(d):18s} fell={str(m['fell']):5s} {stand}  onset pitch {pitch[s]:+5.1f} vx {vx[s]:+.2f}  "
          f"peak3 {pitch[w].max():+5.1f} deg")
