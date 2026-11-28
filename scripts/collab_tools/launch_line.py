"""One line per evaluator run WITH timeseries: the sprint and the launch.
Usage: python launch_line.py <case_dir> [...]
Columns: finish time, clean (completed, no fall, no self-contact), held speed (median vx over the second half of
the run), seconds from the command onset to 2 / 3 / 4 / 5 m/s, the largest nose-down pitch in the first 2 s (and
when), the largest nose-down pitch before 5 m/s, mean pitch after 3 s (+ = nose down), lowest trunk height in the
first 2 s."""
import json
import os
import sys

import numpy as np

print(f"{'label':24s} | 100m s | clean | held m/s | t to 2 / 3 / 4 / 5 m/s        | launch pitch max (at s) | "
      f"max before 5 m/s | pitch after 3 s | min height 0-2 s")
for d in sys.argv[1:]:
    name = os.path.basename(d.rstrip("/"))
    try:
        m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
        z = np.load(os.path.join(d, "timeseries.npz"))
    except Exception as e:
        print(f"{name:24s} | no data ({type(e).__name__})")
        continue
    t, vx, cmd, p, h = z["t"], z["vx"], z["cmd_vx"], np.degrees(z["pitch"]), z["height"]
    on = t[int(np.argmax(cmd > 0.05))]
    clean = bool(m.get("completed")) and not m.get("fell") and not m.get("self_collision")

    def first(v):
        i = np.nonzero((t >= on) & (vx >= v))[0]
        return t[i[0]] - on if i.size else float("nan")
    tt = [first(v) for v in (2.0, 3.0, 4.0, 5.0)]
    w2 = (t >= on) & (t <= on + 2.0)
    i2 = int(np.argmax(np.where(w2, p, -1e9)))
    t5 = on + (tt[3] if np.isfinite(tt[3]) else 1e9)
    w5 = (t >= on) & (t <= t5)
    half = t >= on + 0.5 * (t[-1] - on)
    fin = m.get("run_time_s")
    print(f"{name:24s} | {fin if fin is None else format(fin, '6.2f')} | {'yes' if clean else 'NO ':3s}   | "
          f"{np.median(vx[half]):8.2f} | {tt[0]:5.2f} / {tt[1]:5.2f} / {tt[2]:5.2f} / {tt[3]:5.2f}  | "
          f"{p[i2]:6.1f} deg ({t[i2] - on:4.2f})      | {p[w5].max():6.1f} deg       | "
          f"{p[t > on + 3.0].mean() if (t > on + 3.0).any() else float('nan'):+6.1f} deg      | {h[w2].min():.3f} m")
