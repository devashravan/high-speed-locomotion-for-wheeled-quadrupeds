"""How well the knee load cue (e_c < -0.10) separates swing from stance for the rear legs: compare, per 50 Hz tick, the
cue from the dumped policy input with true wheel contact from sub.npz (any contact substep in the tick).
Usage: python rt_cue_check.py <run dir>"""
import glob, os, sys
import numpy as np

run = sys.argv[1]
ts = np.load(glob.glob(os.path.join(run, "**", "timeseries.npz"), recursive=True)[0])
sb = np.load(os.path.join(run, "sub.npz"))
X = ts["net_in"]
t = ts["t"]
jp = X[:, 54:150].reshape(-1, 6, 16)[:, -1]
la = X[:, 246:342].reshape(-1, 6, 16)[:, -1]
st, nc = sb["t"], sb["nc"]
for leg, ki, wi in (("RL", 10, 2), ("RR", 14, 3)):
    unl = (jp[:, ki] - 0.25 * la[:, ki]) < -0.10
    k = np.searchsorted(st, t)
    contact = np.array([nc[max(0, a - 40):a + 1, wi].max() > 0 if a < len(st) else False for a in k])
    run_mask = ts["vx"] > 5.5
    u, c = unl[run_mask], contact[run_mask]
    print(f"{leg}: sprint ticks {run_mask.sum()}, true contact {100 * c.mean():.0f} %, cue says unloaded {100 * u.mean():.0f} %; "
          f"cue unloaded while in contact {100 * (u & c).sum() / max(c.sum(), 1):.0f} % of contact ticks; "
          f"cue loaded while airborne {100 * (~u & ~c).sum() / max((~c).sum(), 1):.0f} % of air ticks")
