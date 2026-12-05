"""Launch check for the wheel-speed stage (4 Dec): how fast a policy gets up to speed and when the legs start working.

Reads speed_limit_probe.py trace output (trace.npz). Per trace, one row:
  t3 t4 t5 t6   time (s) from the start until the 0.25 s mean of vx first reaches 3 / 4 / 5 / 6 m/s (nan = never)
  stride_on     time (s) of the first rear-wheel lift-off of at least 15 ms (rear normal force < 5 N): when the
                striding gait starts; nan = the legs never lift a rear wheel (pure rolling)
  v_at_on       body speed at that moment (m/s): low = the legs join early, close to the top = they wait for the
                wheels to run out first
  wheel_at_on   mean |rear wheel joint speed| at that moment (rad/s), to compare with the wheel limit W
  vx_3s         mean vx over 2.5-3.5 s (the early launch)
Usage: python launch_summary.py label=path/trace.npz [label=...]
"""
import sys

import numpy as np

DT = 0.0005
LEGS = ["FL", "FR", "RL", "RR"]


def first_cross(t, v, x):
    i = np.nonzero(v >= x)[0]
    return float(t[i[0]]) if len(i) else float("nan")


def summarize(path):
    z = np.load(path)
    names = list(z["names"])
    t, vx, fn, dq = z["t"], z["vx"], z["fn"], z["dq"]
    k = max(1, int(round(0.25 / DT)))
    vs = np.convolve(vx, np.ones(k) / k, mode="same")
    r = {f"t{x}": first_cross(t, vs, x) for x in (3, 4, 5, 6)}
    on = float("nan")
    for leg in ("RL", "RR"):
        air = fn[:, LEGS.index(leg)] < 5
        e = np.diff(np.concatenate([[0], air.astype(int), [0]]))
        s0, s1 = np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]
        long = [a for a, b in zip(s0, s1) if b - a >= 30 and t[a] > 0.3]   # skip the drop at spawn
        if long:
            on = np.nanmin([on, t[long[0]]])
    r["stride_on"] = on
    if np.isfinite(on):
        i = int(np.searchsorted(t, on))
        r["v_at_on"] = float(vs[i])
        wc = [names.index(f"{lg}_wheel_joint") for lg in ("RL", "RR")]
        r["wheel_at_on"] = float(np.abs(dq[max(0, i - k):i + 1][:, wc]).mean())
    else:
        r["v_at_on"] = r["wheel_at_on"] = float("nan")
    m = (t >= 2.5) & (t <= 3.5)
    r["vx_3s"] = float(vx[m].mean()) if m.any() else float("nan")
    return r


COLS = ["t3", "t4", "t5", "t6", "stride_on", "v_at_on", "wheel_at_on", "vx_3s"]

if __name__ == "__main__":
    print(f"{'trace':<20}" + "".join(f"{c:>12}" for c in COLS))
    for item in sys.argv[1:]:
        lab, p = item.split("=", 1)
        r = summarize(p)
        print(f"{lab:<20}" + "".join(f"{r[c]:12.2f}" for c in COLS))
