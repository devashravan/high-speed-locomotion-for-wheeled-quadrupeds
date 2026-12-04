"""Speed facts of evaluator run dirs from timeseries.npz (dash window from the command step): peak vx (max of the
trunk vx), time to 100 m (first px - px0 >= 100), time to 20 m, mean vx over the run, max pitch magnitude first 3 s,
wheel gap if in metrics.json. Usage: python run_speed.py <run dir> [...]"""
import json, os, sys
import numpy as np
for d in sys.argv[1:]:
    z = np.load(os.path.join(d, "timeseries.npz"))
    t, px, vx, cmd = z["t"], z["px"], z["vx"], z["cmd_vx"]
    k0 = int(np.argmax(cmd > 0.1))
    t0, x0 = t[k0], px[k0]
    dist = px - x0
    t100 = t[np.argmax(dist >= 100.0)] - t0 if (dist >= 100.0).any() else float("nan")
    t20 = t[np.argmax(dist >= 20.0)] - t0 if (dist >= 20.0).any() else float("nan")
    m3 = (t >= t0) & (t <= t0 + 3.0)
    gap = float("nan")
    mp = os.path.join(d, "metrics.json")
    if os.path.exists(mp):
        m = json.load(open(mp)).get("metrics", {})
        gap = m.get("wheel_gap_min_mm", float("nan"))
    print(f"{d:45s} peak {vx[k0:].max():.3f}  100 m {t100:6.2f} s  20 m {t20:5.2f} s  mean vx {vx[k0:].mean():.2f}"
          f"  |pitch| max 0-3 s {np.degrees(np.abs(z['pitch'][m3]).max()):4.1f} deg  gap {gap:.0f}")
