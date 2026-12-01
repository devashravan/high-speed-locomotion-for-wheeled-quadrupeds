"""Laptop (30 Nov): front (or rear) touchdown statistics from knee_prof.py's sub.npz: peak wheel speed in the first
20 ms against the thigh retraction speed at touchdown, and the fore-aft force of the first 10 ms.
Usage: python td_front.py <label> [...]   env KP_SEEDS="0 1", KP_DELAY=0, TD_AXLE=F|R"""
import os
import sys

import numpy as np

EV = "D:/inter iit/rith-eval-local/out"
SEEDS = os.environ.get("KP_SEEDS", "0 1").split()
LAT = os.environ.get("KP_DELAY", "0")
LEGS = (0, 1) if os.environ.get("TD_AXLE", "F") == "F" else (2, 3)
print(f"{'label':8s} n   trunk  | wheel peak p50  p90  max | >40.0 share | wheel before | thigh speed at td (p10) | -10 ms | knee speed | fore-aft N first 10 ms | impulse N s first 20 ms | whole stance impulse brake / push")
for lab in sys.argv[1:]:
    rows = []
    for s in SEEDS:
        p = os.path.join(EV, f"kp_{lab}_s{s}_l{LAT}", "sub.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        x = z["base_p"][:, 0]
        x = x - x[0]
        i = np.nonzero((x >= 25) & (x <= 100))[0]
        dt = float(z["sim_dt"])
        w, F, bv = z["dq"][i], z["F"][i], z["base_v"][i]
        n60, n20, n10 = int(0.06 / dt), int(0.02 / dt), int(0.01 / dt)
        for leg in LEGS:
            st = F[:, leg, 2] >= 10.0
            d = np.diff(np.concatenate([[0], st.astype(int)]))
            a = [k for k in np.nonzero(d == 1)[0] if k > n60 and not st[k - n60:k].any() and k + 4 * n20 < len(st)]
            jw, jt, jk = 4 * leg + 3, 4 * leg + 1, 4 * leg + 2
            for k in a:
                fx = F[k:k + 4 * n20, leg, 0]
                rows.append([w[k:k + n20, jw].max(), w[k - 1, jw], w[k, jt], w[k - n10, jt], w[k, jk], F[k:k + n10, leg, 0].mean(),
                             F[k:k + n20, leg, 0].sum() * dt, bv[k, 0], np.minimum(fx, 0).sum() * dt, np.maximum(fx, 0).sum() * dt])
    if not rows:
        print(f"{lab:8s} no data")
        continue
    R = np.asarray(rows)
    print(f"{lab:8s} {len(R):3d} {R[:, 7].mean():6.3f} | {np.percentile(R[:, 0], 50):14.2f} {np.percentile(R[:, 0], 90):5.2f} {R[:, 0].max():5.2f} | {100 * (R[:, 0] > 40.0).mean():9.1f} % | "
          f"{R[:, 1].mean():12.2f} | {R[:, 2].mean():14.2f} ({np.percentile(R[:, 2], 10):5.2f}) | {R[:, 3].mean():6.2f} | {R[:, 4].mean():10.2f} | {R[:, 5].mean():22.1f} | "
          f"{R[:, 6].mean():23.3f} | {R[:, 8].mean():18.3f} / {R[:, 9].mean():.3f}")
