"""Command -> steady-speed table of a policy per action delay, from the runs of calib.sh.
usage: fit_cal.py <cal_dir> <out.json>     (table keyed by the delay in physics steps of 5 ms)"""
import json
import sys
from pathlib import Path

import numpy as np

d, out = Path(sys.argv[1]), sys.argv[2]
res = {"source": str(d), "lags": {}}
for ms in (0, 10, 15, 20, 30):
    cmd, spd = [], []
    for p in sorted(d.glob(f"v*_l{ms}"), key=lambda q: float(q.name.split("_")[0][1:])):
        f = p / "timeseries.npz"
        if not f.exists():
            continue
        t = np.load(f)
        cmd.append(float(p.name.split("_")[0][1:]))
        spd.append(float(t["vx"][t["t"] > 6.0].mean()))
    cmd, spd = np.array(cmd), np.array(spd)
    keep = [0]
    for i in range(1, len(cmd)):                  # strictly rising speed only (drop a point that does not rise)
        if spd[i] > spd[keep[-1]] + 0.02:
            keep.append(i)
    res["lags"][str(ms // 5)] = {"cmd": [round(v, 3) for v in cmd[keep]], "speed": [round(v, 3) for v in spd[keep]],
                                 "dropped": [float(v) for i, v in enumerate(cmd) if i not in keep]}
    print(f"{ms:2d} ms  " + "  ".join(f"{c:g}:{s:.2f}" for c, s in zip(cmd, spd)))
Path(out).write_text(json.dumps(res, indent=1))
