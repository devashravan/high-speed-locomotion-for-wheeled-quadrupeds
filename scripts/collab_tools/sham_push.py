"""Sham-push check: apply the push_cmp / delay_cmp per-push measures to NO-PUSH runs at the push times of the paired
push runs. What the gait alone scores on roll peak, side shift, vx dip and settle.
Usage: sham_push.py <dir> <label> <lat>   (dir contains <label>_l<lat>_p0_s* and <label>_l<lat>_p250_s*)"""
import glob
import sys

import numpy as np

D, lab, lat = sys.argv[1], sys.argv[2], sys.argv[3]


def measures(z, starts):
    t = z["t"]; dt = float(np.median(np.diff(t)))
    roll = np.degrees(z["roll"]); rows = []
    for s in starts:
        a, b = max(0, s - int(0.5 / dt)), min(len(t), s + int(1.5 / dt))
        if b - s < int(0.5 / dt):
            continue
        pre, post = slice(a, s), slice(s, b)
        r0, v0 = roll[pre].mean(), z["vx"][pre].mean()
        bad = (np.abs(roll[post] - r0) > 3.0) | (np.abs(z["vy"][post]) > 0.25)
        settle = (np.nonzero(bad)[0][-1] + 1) * dt if bad.any() else 0.0
        bad_r = np.abs(roll[post] - r0) > 3.0
        bad_v = np.abs(z["vy"][post]) > 0.25
        sr = (np.nonzero(bad_r)[0][-1] + 1) * dt if bad_r.any() else 0.0
        sv = (np.nonzero(bad_v)[0][-1] + 1) * dt if bad_v.any() else 0.0
        rows.append((np.abs(roll[post] - r0).max(), abs(z["py"][b - 1] - z["py"][s]), v0 - z["vx"][post].min(),
                     settle, sr, sv))
    return rows


for kind in ("p250", "p0"):
    rows = []
    for p in sorted(glob.glob(f"{D}/{lab}_l{lat}_p250_s*")):
        zp = np.load(f"{p}/timeseries.npz")
        push = zp["pushing"] > 0
        starts = np.nonzero(push[1:] & ~push[:-1])[0] + 1
        q = p.replace("_p250_", "_p0_") if kind == "p0" else p
        try:
            z = np.load(f"{q}/timeseries.npz")
        except Exception:                                      # noqa: BLE001
            continue
        rows += measures(z, starts)
    a = np.array(rows)
    m = a.mean(0)
    print(f"{lab} {lat} ms {'PUSH ' if kind == 'p250' else 'SHAM '}: roll pk {m[0]:5.1f} | side {m[1]:5.2f} | "
          f"dip {m[2]:5.2f} | settle {m[3]:4.2f} (roll-only {m[4]:4.2f}, vy-only {m[5]:4.2f}) | n {len(a)}")
