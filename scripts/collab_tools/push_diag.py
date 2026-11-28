"""Replay push_teacher.py's stance estimator on a logged run (absolute joint positions from timeseries.npz) and
compare with the FK ground contact: share of cruise samples where the push pulse window (u in [0.35, 0.9]) is open,
estimated stance durations, and agreement with 'wheel down' from full FK. Usage: push_diag.py <run dir> [...]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from yaw_gate import LIFT, R_WHEEL, wheel_tracks  # noqa: E402

L1, L2 = 0.25, 0.2209
for d in sys.argv[1:]:
    z = np.load(os.path.join(d, "timeseries.npz"))
    vx = z["vx"]
    idx = np.nonzero(vx > 4.5)[0]
    jp = z["jpos"]
    pos, _ = wheel_tracks(z, idx)
    down = (pos[..., 2] - R_WHEEL) <= LIFT
    for n, leg in enumerate(("FL", "FR", "RL", "RR")):
        q1, q2 = jp[:, 4 * n + 1], jp[:, 4 * n + 2]
        e = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
        emax, tc, est, opn, durs = 0.0, 0.0, [], [], []
        for i in range(len(e)):
            emax = max(e[i], emax - 0.15 * 0.02)
            if e[i] > emax - 0.015:
                tc += 0.02
            else:
                if tc > 0:
                    durs.append(tc)
                tc = 0.0
            est.append(tc > 0)
            u = tc / 0.14
            opn.append(0.35 <= u <= 0.90)
        est, opn = np.array(est)[idx], np.array(opn)[idx]
        agree = (est == down[:, n]).mean()
        print(f"{os.path.basename(d)} {leg}: est stance share {est.mean():.2f} (FK down {down[:, n].mean():.2f}, agree {agree:.2f}) "
              f"pulse window open {opn.mean():.2f}  est stance mean {1000 * np.mean(durs):.0f} ms  e range {1000 * (e.max() - e.min()):.0f} mm")
