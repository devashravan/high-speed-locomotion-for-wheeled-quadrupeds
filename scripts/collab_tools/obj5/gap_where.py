"""Where does the same-side front-rear wheel gap get small? From sub.npz (physics rate) axle positions (4 wheels): for
each side, the per-step distance front-rear (same y sign in the body frame), its min / p1 / p5 / median over the dash
window, and at the overall minimum the joint angles of that side's front and rear legs (thigh, calf) and the time.
Sides are found from the axle y in the body frame at the first dash step (no assumption on the column order).
Usage: python gap_where.py <run dir> [...]"""
import glob, os, sys
import numpy as np
for d in sys.argv[1:]:
    ts = glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0]
    with np.load(ts) as tz:
        t0 = float(tz["t"][np.argmax(tz["cmd_vx"] > 0.1)])
    s = np.load(os.path.join(d, "sub.npz"))
    m = s["t"] >= t0
    P, R, B, q, t = s["axle_p"][m], s["base_R"][m], s["base_p"][m], s["q"][m], s["t"][m]
    pb = np.einsum("nji,nkj->nki", R, P - B[:, None, :])        # body frame (R maps body -> world)
    y0, x0 = pb[0, :, 1], pb[0, :, 0]
    left = [i for i in range(4) if y0[i] > 0]; right = [i for i in range(4) if y0[i] <= 0]
    out = []
    for side, ids in (("L", left), ("R", right)):
        f, r = (ids[0], ids[1]) if x0[ids[0]] > x0[ids[1]] else (ids[1], ids[0])
        g = np.linalg.norm(P[:, f] - P[:, r], axis=1) * 1000.0
        k = int(np.argmin(g))
        legs = {"L": (1, 9), "R": (5, 13)}[side]          # joint cols: FL thigh 1 / RL thigh 9, FR 5 / RR 13
        out.append(f"{side}: min {g.min():5.1f} p1 {np.percentile(g, 1):5.1f} p5 {np.percentile(g, 5):5.1f} med {np.median(g):5.1f}"
                   f" @t {t[k]:6.2f} front thigh/calf {q[k, legs[0]]:+.2f}/{q[k, legs[0] + 1]:+.2f}"
                   f" rear thigh/calf {q[k, legs[1]]:+.2f}/{q[k, legs[1] + 1]:+.2f}")
    print(f"== {d}\n   " + "\n   ".join(out))
