"""Substep check analysis. Usage: substep_ana.py <substep dir> <earlier screen dir> [<substep dir> <screen dir> ...]
Per run (substep.npz from substep_eval.py): replay check (end distance / verdict vs the earlier screen run of the same
name), event time (fall = end; else first self / body contact tick from timeseries), and per leg joint of FL (and the
max over the other legs) in two windows, STEADY (progress 10-20 m) and LAST (1 s before the event), at substep rate:
  clip  = share of substeps where the requested torque is outside the allowed [lo, hi] (the motor clips it),
  short = mean |requested| - |allowed| on the clipped substeps (N m),
  req95 = 95th percentile of |requested| / |allowed limit on that side|,
  stop  = min distance to the joint's travel stop (rad), and share of substeps within 0.05 rad of a stop."""
import glob
import json
import os
import sys

import numpy as np

pairs = list(zip(sys.argv[1::2], sys.argv[2::2]))


def verdict(d):
    me = json.load(open(f"{d}/metrics.json"))["metrics"]
    v = "fell" if me.get("fell") else "self" if me.get("self_collision") else "body" if me.get("body_contact") else \
        "ok" if me.get("completed") else "dnf"
    z = np.load(f"{d}/timeseries.npz")
    return v, float(z["progress"][-1]), z, me


for sub, ref in pairs:
    print(f"######## {sub}")
    for d in sorted(glob.glob(f"{sub}/P__*")):
        if not os.path.isdir(d) or not os.path.exists(f"{d}/substep.npz"):
            continue
        v, dist, z, me = verdict(d)
        r = f"{ref}/{os.path.basename(d)}"
        rv, rd = (verdict(r)[:2] if os.path.exists(f"{r}/metrics.json") else ("?", np.nan))
        s = np.load(f"{d}/substep.npz")
        names = [str(x) for x in s["names"]]
        t, q, req, lo, hi = s["t"], s["q"], s["tau_des"], s["lo"], s["hi"]
        tt = z["t"]
        if v == "fell":
            te = tt[-1]
        elif v == "self" and z["self_contacts"].any():
            te = tt[int(np.argmax(z["self_contacts"] > 0))]
        elif v == "body" and z["body_contacts"].any():
            te = tt[int(np.argmax(z["body_contacts"] > 0))]
        else:
            te = tt[-1]
        p = z["progress"]
        k10, k20 = np.searchsorted(p, 10.0), np.searchsorted(p, 20.0)
        ts0, ts1 = (tt[min(k10, len(tt) - 1)], tt[min(k20, len(tt) - 1)]) if k20 < len(tt) and k20 > k10 else (tt[0] + 1.5, te - 1.0)
        wins = {"STEADY": (t >= ts0) & (t <= min(ts1, te - 1.0)), "LAST": (t >= te - 1.0) & (t <= te)}
        lim = np.where(req >= 0, hi, -lo)
        clipped = (req > hi + 1e-6) | (req < lo - 1e-6)
        ratio = np.abs(req) / np.where(np.abs(lim) > 1e-6, np.abs(lim), np.nan)
        dstop = np.minimum(q - s["jnt_lo"], s["jnt_hi"] - q)
        dstop = np.where(s["jnt_limited"], dstop, np.inf)
        print(f"{os.path.basename(d):22s} {v:4s} at {dist:5.1f} m (earlier run: {rv} at {rd:5.1f} m)  event t {te:5.2f} s, "
              f"{len(t)} substeps")
        for w, m in wins.items():
            if m.sum() < 10:
                print(f"   {w:6s} (too few substeps)")
                continue
            cells = []
            for j in ("hip", "thigh", "calf"):
                c = names.index(f"FL_{j}_joint")
                cl = clipped[m, c]
                sh = (np.abs(req[m, c]) - np.abs(lim[m, c]))[cl]
                dl, dh = q[m, c] - s["jnt_lo"][c], s["jnt_hi"][c] - q[m, c]
                side = "lo" if dl.min() < dh.min() else "hi"
                cells.append(f"{j} clip {cl.mean():4.2f} short {sh.mean() if sh.size else 0:4.1f} req95 {np.nanpercentile(ratio[m, c], 95):4.2f} "
                             f"stop {np.min(dstop[m, c]):+5.3f}{side}/{(dstop[m, c] < 0.05).mean():4.2f}")
            other = [c for c, n in enumerate(names) if not n.startswith("FL_") and "wheel" not in n]
            oc = max(clipped[m][:, c].mean() for c in other)
            onm = names[other[int(np.argmax([clipped[m][:, c].mean() for c in other]))]]
            ost = min(np.min(dstop[m, c]) for c in other)
            print(f"   {w:6s} FL " + " | ".join(cells) + f" || other legs: max clip {oc:4.2f} ({onm}), min stop {ost:5.3f}")
print("joint ranges (rad):")
s = np.load(sorted(glob.glob(f"{pairs[0][0]}/P__*/substep.npz"))[0])
for n, a, b, l in zip(s["names"], s["jnt_lo"], s["jnt_hi"], s["jnt_limited"]):
    if "wheel" not in str(n):
        print(f"   {str(n):16s} {a:+.3f} .. {b:+.3f}  limited {bool(l)}")
