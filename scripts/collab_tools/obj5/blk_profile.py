"""Where does the time go on 10 cm blocks? Laptop physics-rate logs of block runs (rt_runs/*/subon_*_blk): share of time
and distance at forward speed bands, number and length of stalls (vx < 0.5 m/s for > 0.2 s), and the speed while moving."""
import glob, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
for d in sorted(glob.glob(os.path.join(H, "rt_runs", "*", "subon_*_blk"))):
    f = os.path.join(d, "timeseries.npz")
    if not os.path.exists(f):
        continue
    z = np.load(f)
    t, vx = z["t"], z["vx"]
    x = z["x"] if "x" in z.files else np.concatenate([[0.0], np.cumsum(0.5 * (vx[1:] + vx[:-1]) * np.diff(t))])
    dt = np.gradient(t)
    m = t > 1.0
    tt = dt[m].sum()
    bands = [(-9, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 9)]
    sh = " ".join(f"{lo:.1f}-{hi:.1f}:{100 * dt[m][(vx[m] >= lo) & (vx[m] < hi)].sum() / tt:3.0f}%" for lo, hi in bands)
    slow = (vx < 0.5) & m
    edges = np.diff(slow.astype(int))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    if slow[0]:
        starts = np.r_[0, starts]
    if slow[-1]:
        ends = np.r_[ends, len(slow) - 1]
    durs = [t[e] - t[s] for s, e in zip(starts, ends) if t[e] - t[s] > 0.2]
    mv = vx[m & (vx >= 0.5)]
    print(f"{os.path.relpath(d, os.path.join(H, 'rt_runs')):34s} T {t[-1]:5.1f}s x {x[-1]:5.1f}m mean {x[-1] / max(t[-1], 1e-6):.2f} | "
          f"{sh} | stalls {len(durs)} total {sum(durs):4.1f}s | moving mean {mv.mean() if mv.size else 0:.2f}")
    keys = [k for k in z.files]
print("keys:", keys)
