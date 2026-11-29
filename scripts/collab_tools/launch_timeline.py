"""Launch nose dip vs leg tuck timeline (the team lead, 24 Nov evening: "the robot seems to fix the starting nose dive by tucking
its legs in"). Per evaluator run (timeseries.npz): from command onset, 0.1 s bins for the first 3 s, then cruise means.
Columns: pitch (deg, as logged), body height, vx, front / rear thigh and calf angle relative to the deploy default pose
(rad, mean of the two legs), same-side front-rear wheel-centre distance (mm, FK, min of left / right).
Usage: launch_timeline.py <case dir> [...]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stance_report import DEFAULT, gaps  # noqa: E402

FT, RT, FC, RC = [1, 5], [9, 13], [2, 6], [10, 14]   # deploy order FL FR RL RR x (hip thigh calf wheel)


def onset(z):
    c = z["cmd_vx"]
    i = int(np.argmax(c > 0.1))
    return i if c[i] > 0.1 else 0


def row(z, sl, q, g):
    return (f"{np.degrees(z['pitch'][sl]).mean():+7.1f} {np.degrees(z['pitch'][sl]).max():+7.1f} "
            f"{z['height'][sl].mean():6.3f} {z['vx'][sl].mean():5.2f} "
            f"{(q[sl][:, FT] - DEFAULT[FT]).mean():+6.3f} {(q[sl][:, FC] - DEFAULT[FC]).mean():+6.3f} "
            f"{(q[sl][:, RT] - DEFAULT[RT]).mean():+6.3f} {(q[sl][:, RC] - DEFAULT[RC]).mean():+6.3f} {g[sl].min():6.0f}")


for case in sys.argv[1:]:
    z = np.load(os.path.join(case, "timeseries.npz"))
    q = z["jpos"]
    g = gaps(q)
    dt = float(np.median(np.diff(z["t"])))
    i0 = onset(z)
    print(f"== {case}  onset t={z['t'][i0]:.2f} s  dt={dt:.3f}")
    print(" window      pitch  pitchmx height    vx  Fthigh  Fcalf  Rthigh  Rcalf  gapmin")
    sl = slice(max(i0 - int(0.5 / dt), 0), i0)
    print(f" stand-0.5s {row(z, sl, q, g)}")
    n = int(round(0.1 / dt))
    for k in range(30):
        sl = slice(i0 + k * n, i0 + (k + 1) * n)
        if sl.stop > len(q):
            break
        print(f" +{k / 10:.1f}-{(k + 1) / 10:.1f}s {row(z, sl, q, g)}")
    for a, b in ((3, 6), (6, 12)):
        sl = slice(i0 + int(a / dt), min(i0 + int(b / dt), len(q)))
        if sl.stop - sl.start > 5:
            print(f" +{a}-{b}s avg  {row(z, sl, q, g)}")
