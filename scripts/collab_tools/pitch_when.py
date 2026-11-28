"""When and where the pitch peak happens (needs a run WITH timeseries). Positive pitch = nose down.
Usage: python pitch_when.py <case_dir> [...]"""
import os
import sys

import numpy as np

for d in sys.argv[1:]:
    z = np.load(os.path.join(d, "timeseries.npz"))
    t, p, px, vx = z["t"], np.degrees(z["pitch"]), z["px"], z["vx"]
    i, j = int(np.argmax(p)), int(np.argmin(p))
    print(f"{os.path.basename(d):14s} nose-down peak {p[i]:6.1f} deg at t {t[i]:5.2f} s x {px[i]:6.2f} m vx {vx[i]:4.2f} | "
          f"nose-up peak {p[j]:6.1f} deg at t {t[j]:5.2f} s x {px[j]:6.2f} m | mean after 3 s {p[t > 3].mean():5.1f}")
    for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 30)):
        w = (t >= lo) & (t < hi)
        if w.any():
            print(f"    t {lo:2d}-{hi:2d} s: pitch {p[w].min():6.1f} .. {p[w].max():6.1f} deg, x {px[w][0]:6.2f} -> {px[w][-1]:6.2f}")
