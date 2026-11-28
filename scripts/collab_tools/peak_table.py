"""Peak / best 1 s / cruise speed table for evaluator runs. Usage: peak_table.py <dir with one run per subdir>"""
import glob
import json
import os
import sys

import numpy as np

print(f"{'policy_cmd':18s} {'100m s':>7s} {'peak':>6s} {'best 1s':>8s} {'cruise 50-100 m':>16s}  clean")
for d in sorted(glob.glob(os.path.join(sys.argv[1], "*"))):
    if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "metrics.json")):
        continue
    m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    z = np.load(os.path.join(d, "timeseries.npz"))
    t, vx, p = z["t"], z["vx"], z["progress"]
    k = max(1, int(round(1.0 / float(np.median(np.diff(t))))))
    best = float(np.convolve(vx, np.ones(k) / k, "valid").max())
    w = (p >= 50) & (p <= 100)
    ok = m["completed"] and not m["fell"] and not m["self_collision"]
    print(f"{os.path.basename(d):18s} {m['run_time_s']:7.2f} {vx.max():6.2f} {best:8.2f} {vx[w].mean():16.2f}  {ok}")
