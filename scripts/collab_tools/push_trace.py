"""Laptop (30 Nov, no training): what a model does after the battery's push at top speed, from the traces that
local_push.py leaves in rith-eval-local/out/lp_<label>_<side>_s<seed>/timeseries.npz.
Usage: python push_trace.py <label> [<label> ...]
Per label (mean over its recorded pushes): speed in the second before the push, mean speed 1-4 s after, the lowest
half second inside 4 s, speed 4-6 s after, largest pitch / roll and sideways move inside 4 s, falls / self-contacts,
and how many pushes count as "recovered" by (a) the evaluator's own tolerance = max(0.2, 1.5 x the planar speed error
in the second before the push) and (b) ONE fixed tolerance for every model (default 1.33 m/s = 1.5 x m3's own error
before the push, env PT_TOL), both with the evaluator's rule: the error stays inside the tolerance for 0.5 s somewhere
in the 4 s after the push."""
import glob
import json
import os
import sys

import numpy as np

EV = "D:/inter iit/rith-eval-local/out"
TOL = float(os.environ.get("PT_TOL", "1.33"))
PUSH_DUR, WINDOW, SETTLED = 0.1, 4.0, 0.5


def one(d):
    z = np.load(d + "/timeseries.npz")
    m = json.load(open(d + "/metrics.json"))
    t, vx = z["t"], z["vx"]
    p = np.nonzero(z["pushing"] > 0)[0]
    if p.size == 0:
        return None
    tp = float(t[p[0]])
    dt = float(np.median(np.diff(t)))
    verr = np.hypot(vx - z["cmd_vx"], z["vy"] - z["cmd_vy"])
    pre = (t >= tp - 1.0) & (t < tp)
    own = max(0.2, 1.5 * float(verr[pre].mean()))
    after = np.nonzero((t >= tp + PUSH_DUR) & (t <= tp + WINDOW))[0]
    n = max(1, int(round(SETTLED / dt)))

    def rec(tol):
        if after.size < n:
            return False
        worst = np.lib.stride_tricks.sliding_window_view(verr[after], n).max(axis=1)
        return bool((worst <= tol).any())

    w = (t >= tp) & (t <= tp + WINDOW)
    lo = np.lib.stride_tricks.sliding_window_view(vx[w], n).mean(axis=1).min() if w.sum() >= n else float("nan")
    a14 = (t >= tp + 1.0) & (t <= tp + 4.0)
    a46 = (t >= tp + 4.0) & (t <= tp + 6.0)
    mm = m["metrics"]
    return dict(pre=float(vx[pre].mean()), a14=float(vx[a14].mean()), lo=float(lo),
                a46=float(vx[a46].mean()) if a46.any() else float("nan"),
                pitch=float(np.degrees(np.abs(z["pitch"][w]).max())), roll=float(np.degrees(np.abs(z["roll"][w]).max())),
                lat=float(np.abs(z["py"][w] - z["py"][p[0]]).max()), own_tol=own, rec_own=rec(own), rec_fix=rec(TOL),
                fell=bool(mm.get("fell")), selfc=bool(mm.get("self_collision")), t100=float(mm.get("dash_time_s", float("nan"))),
                yawcmd=float(np.abs(z["cmd_wz"][w]).max()))


print(f"fixed tolerance {TOL} m/s; evaluator rule: error inside the tolerance for {SETTLED} s within {WINDOW} s of the push")
print(f"{'label':8s} {'n':>2s} {'before':>7s} {'1-4 s':>6s} {'low 0.5 s':>9s} {'4-6 s':>6s} {'pitch':>6s} {'roll':>5s} {'side m':>6s} "
      f"{'own tol':>7s} {'rec own':>7s} {'rec fix':>7s} {'fell':>4s} {'self':>4s} {'100 m s':>7s} {'max yaw cmd':>11s}")
for lab in sys.argv[1:]:
    rows = [r for r in (one(d) for d in sorted(glob.glob(f"{EV}/lp_{lab}_*_s*")) if os.path.exists(d + "/timeseries.npz")) if r]
    if not rows:
        print(f"{lab:8s} no traces")
        continue
    g = lambda k: float(np.nanmean([r[k] for r in rows]))
    print(f"{lab:8s} {len(rows):2d} {g('pre'):7.2f} {g('a14'):6.2f} {g('lo'):9.2f} {g('a46'):6.2f} {max(r['pitch'] for r in rows):6.1f} "
          f"{max(r['roll'] for r in rows):5.1f} {g('lat'):6.2f} {g('own_tol'):7.2f} {sum(r['rec_own'] for r in rows):4d}/{len(rows):<2d} "
          f"{sum(r['rec_fix'] for r in rows):4d}/{len(rows):<2d} {sum(r['fell'] for r in rows):4d} {sum(r['selfc'] for r in rows):4d} "
          f"{g('t100'):7.2f} {max(r['yawcmd'] for r in rows):11.2f}")
    print(f"         mean of the runs' largest pitch / roll {g('pitch'):.1f} / {g('roll'):.1f} deg | largest single sideways move {max(r['lat'] for r in rows):.2f} m")
