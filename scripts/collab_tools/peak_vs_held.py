"""Held speed vs instantaneous peaks for evaluator runs: forward speed held (evaluator metric), max instantaneous body
vx, max 1 s average vx, max horizontal speed of the base position. Usage: peak_vs_held.py <run_dir> [...]"""
import json
import os
import sys

import numpy as np

for d in sys.argv[1:]:
    try:
        z = np.load(os.path.join(d, "timeseries.npz"))
        m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    except Exception:                                       # noqa: BLE001
        continue
    t, vx = z["t"], z["vx"]
    w = max(1, int(round(1.0 / float(np.median(np.diff(t))))))
    v1 = np.convolve(vx, np.ones(w) / w, "valid")
    sp = np.hypot(np.gradient(z["px"], t), np.gradient(z["py"], t))
    print(f"{os.path.basename(d.rstrip('/')):40s} held {m.get('vx_held', float('nan')):.2f}  max vx {vx.max():.2f}  "
          f"max 1s-avg {v1.max():.2f}  max xy speed {sp.max():.2f}  100m {m.get('dash_time_s')}")
