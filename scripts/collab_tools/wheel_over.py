"""Where do wheel joint speeds exceed 45 rad/s? Scans every case of a battery folder (timeseries jvel, wheel columns
3/7/11/15): per case max |wheel speed| and time share above 45, and at the worst tick: vx, wz, total vertical GRF,
the wheel's command (action x 5), pushing flag. Usage: wheel_over.py <battery dir> [<battery dir> ...]"""
import glob
import os
import sys

import numpy as np

W = [3, 7, 11, 15]
for root in sys.argv[1:]:
    rows = []
    for f in glob.glob(os.path.join(root, "*", "*", "timeseries.npz")):
        z = np.load(f)
        wv = np.abs(z["jvel"][:, W])
        i, w = np.unravel_index(np.argmax(wv), wv.shape)
        rows.append((float(wv.max()), float((wv > 45).mean()), os.path.relpath(os.path.dirname(f), root), float(z["vx"][i]),
                     float(z["wz"][i]), float(z["grf_total"][i]), float(z["actions"][i, W[w]] * 5.0), int(z["pushing"][i]),
                     ["FL", "FR", "RL", "RR"][w], float(z["t"][i])))
    rows.sort(reverse=True)
    n_over = sum(r[0] > 45 for r in rows)
    print(f"{root}: {len(rows)} cases, {n_over} with a wheel above 45 rad/s")
    for r in rows[:10]:
        print(f"  max {r[0]:5.1f} ({100 * r[1]:.2f} % of time >45)  {r[2]:28s} {r[8]} t {r[9]:.2f}  vx {r[3]:5.2f} wz {r[4]:+.2f}  "
              f"GRF {r[5]:5.0f} N  wheel cmd {r[6]:6.1f}  pushing {r[7]}")
