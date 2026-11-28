"""Command, speed, pitch (+ = nose down) and height every 0.25 s for the first 4 s after the command onset.
Usage: python launch_trace.py <case_dir> [...]"""
import json
import sys

import numpy as np

for d in sys.argv[1:]:
    m = json.load(open(d + "/metrics.json"))["metrics"]
    z = np.load(d + "/timeseries.npz")
    t, vx, cmd, p, h = z["t"], z["vx"], z["cmd_vx"], np.degrees(z["pitch"]), z["height"]
    on = t[np.argmax(cmd > 0.05)]
    print(f"== {d}: fell {m.get('fell')} cause {m.get('fall_cause')} self {m.get('self_collision')} "
          f"ends {t[-1] - on:.2f} s after onset")
    for a in np.arange(0.0, min(t[-1] - on, 4.0) + 1e-9, 0.25):
        i = int(np.argmin(np.abs(t - (on + a))))
        print(f"  t+{a:4.2f} s  cmd {cmd[i]:4.2f}  vx {vx[i]:5.2f}  pitch {p[i]:6.1f}  height {h[i]:.3f}")
