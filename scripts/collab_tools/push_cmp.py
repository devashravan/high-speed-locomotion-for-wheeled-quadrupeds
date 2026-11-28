"""How much does a push disturb the robot? Per policy and push level (3 alternating side pushes at max command, 6
seeds), measured in the 1.5 s after each push starts, relative to the 0.5 s before it:
  roll peak (deg), pitch excursion (deg), yaw-rate peak (rad/s), sideways speed peak (m/s), sideways shift (m),
  forward speed dip (m/s), body height dip (mm), settle time = last moment |roll| > 3 deg or |vy| > 0.25 m/s (s).
Mean over all pushes; 'worst' = max roll over all pushes. Usage: push_cmp.py <dir> <label> [...]"""
import glob
import sys

import numpy as np

D = sys.argv[1]
print("policy        push          | falls | roll pk  worst | pitch | wz pk | vy pk | side m | vx dip | h dip mm | settle s")
for lab in sys.argv[2:]:
    for f, d in (("250", "0.1"), ("350", "0.1"), ("450", "0.1"), ("450", "0.2")):
        rows, falls, n = [], 0, 0
        for p in sorted(glob.glob(f"{D}/{lab}_f{f}_d{d}_s*")):
            try:
                z = np.load(f"{p}/timeseries.npz")
            except Exception:                                  # noqa: BLE001
                continue
            n += 1
            t, push = z["t"], z["pushing"] > 0
            dt = float(np.median(np.diff(t)))
            roll, pitch = np.degrees(z["roll"]), np.degrees(z["pitch"])
            fell = bool(np.abs(roll).max() > 60 or np.abs(pitch).max() > 60)
            falls += fell
            starts = np.nonzero(push[1:] & ~push[:-1])[0] + 1
            for s in starts:
                a, b = max(0, s - int(0.5 / dt)), min(len(t), s + int(1.5 / dt))
                if b - s < int(0.5 / dt):
                    continue
                pre = slice(a, s); post = slice(s, b)
                r0, p0, v0, h0 = roll[pre].mean(), pitch[pre].mean(), z["vx"][pre].mean(), z["height"][pre].mean()
                dr = np.abs(roll[post] - r0)
                bad = (np.abs(roll[post] - r0) > 3.0) | (np.abs(z["vy"][post]) > 0.25)
                settle = (np.nonzero(bad)[0][-1] + 1) * dt if bad.any() else 0.0
                rows.append((dr.max(), np.abs(pitch[post] - p0).max(), np.abs(z["wz"][post]).max(),
                             np.abs(z["vy"][post]).max(), abs(z["py"][b - 1] - z["py"][s]), v0 - z["vx"][post].min(),
                             1000 * (h0 - z["height"][post].min()), settle))
        if not rows:
            continue
        a = np.array(rows)
        m = a.mean(0)
        print(f"{lab:13s} {f} N x {d} s | {falls}/{n}   | {m[0]:6.1f} {a[:, 0].max():6.1f} | {m[1]:5.1f} | {m[2]:5.2f} | "
              f"{m[3]:5.2f} | {m[4]:6.2f} | {m[5]:6.2f} | {m[6]:7.0f}  | {m[7]:5.2f}")
