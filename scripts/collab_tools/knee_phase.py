"""When and why does the calf reach its straight stop? (27 Nov, Objective A). Uses joint-audit runs that logged per-wheel
ground force (XT_EVAL_WHEEL_LOG=1): timeseries jpos, jvel, tau (applied, policy-rate), wheel_force_w.
Per leg, over the steady part (vx >= 0.9 x median of the top half):
  near    = calf within 0.05 rad of the straight stop (-0.86) or past it
  share of ticks near; of the near ticks: share in STANCE (wheel normal force > 10 N) vs SWING;
  in near ticks: mean applied calf torque (+ = extension, toward the stop), mean calf speed (+ = extending),
                 mean thigh speed, mean wheel normal force
  share of stance ticks near, share of swing ticks near
  timing: mean time from touchdown to the first near tick of that stance, and stance duration (ms)
Usage: knee_phase.py <glob of run dirs>"""
import glob
import sys

import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
for d in sorted(glob.glob(sys.argv[1])):
    try:
        z = np.load(f"{d}/timeseries.npz")
    except Exception:                                           # noqa: BLE001
        continue
    if "wheel_force_w" not in z:
        print(d, "no wheel_force_w"); continue
    vx, t = z["vx"], z["t"]
    keep = vx >= 0.9 * np.median(vx[vx > np.median(vx)])
    dt = float(np.median(np.diff(t)))
    q, w, tau = z["jpos"][keep], z["jvel"][keep], z["tau"][keep]
    fz = -z["wheel_force_w"][keep][:, :, 2]
    print(f"== {d}  vx {vx[keep].mean():.2f}  ticks {keep.sum()}")
    print("   leg | near % | near: stance / swing % | tau_calf  w_calf  w_thigh  Fz | stance near %  swing near % | "
          "touchdown->near ms  stance ms")
    for k, leg in enumerate(LEGS):
        c, th = 4 * k + 2, 4 * k + 1
        near = (-0.86 - q[:, c]) < 0.05
        st = fz[:, k] > 10.0
        td = np.nonzero(st[1:] & ~st[:-1])[0] + 1
        lo = np.nonzero(~st[1:] & st[:-1])[0] + 1
        first, dur = [], []
        for a in td:
            b = lo[lo > a]
            if not b.size:
                continue
            seg = near[a:b[0]]
            dur.append((b[0] - a) * dt)
            if seg.any():
                first.append(np.argmax(seg) * dt)
        n = max(near.sum(), 1)
        print(f"   {leg}  | {100 * near.mean():5.1f}  | {100 * (near & st).sum() / n:5.1f} / {100 * (near & ~st).sum() / n:5.1f}"
              f"        | {tau[near, c].mean():7.1f} {w[near, c].mean():7.2f} {w[near, th].mean():7.2f} {fz[near, k].mean():5.0f} | "
              f"{100 * near[st].mean():6.1f}        {100 * near[~st].mean():6.1f}      | "
              f"{1000 * np.mean(first) if first else float('nan'):7.0f}            {1000 * np.mean(dur) if dur else float('nan'):5.0f}")
