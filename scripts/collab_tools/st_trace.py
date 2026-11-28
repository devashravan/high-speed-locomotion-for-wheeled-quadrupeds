"""Trace one leg of a teacher run over 1 s: calf / thigh action, joint pos, wheel-centre height (FK), base height,
roll, pitch. Usage: st_trace.py <run dir> <leg 0-3> <t0>"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from yaw_gate import R_WHEEL, wheel_tracks  # noqa: E402

d, leg, t0 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
z = np.load(f"{d}/timeseries.npz")
t = z["t"]
idx = np.nonzero((t >= t0) & (t < t0 + 1.0))[0]
pos, _ = wheel_tracks(z, idx)
print(" t     a_thigh a_calf | q_thigh q_calf | wheel h mm (FL FR RL RR) | base z  roll  pitch")
for k, i in enumerate(idx[::2]):
    kk = 2 * k
    a, q = z["actions"][i], z["jpos"][i]
    hs = " ".join(f"{1000 * (pos[kk, j, 2] - R_WHEEL):5.1f}" for j in range(4))
    print(f"{t[i]:5.2f}  {a[4 * leg + 1]:6.2f} {a[4 * leg + 2]:6.2f} | {q[4 * leg + 1]:6.3f} {q[4 * leg + 2]:6.3f} | {hs} | "
          f"{z['pz'][i]:.3f} {np.degrees(z['roll'][i]):5.1f} {np.degrees(z['pitch'][i]):5.1f}")
