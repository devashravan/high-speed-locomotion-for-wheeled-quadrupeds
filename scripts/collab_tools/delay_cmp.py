"""Objective B step 1a table: per policy, latency (0 / 30 ms) and push (none / 250 N x 0.1 s x 3), 6 seeds.
From metrics.json: falls, self-collision runs, completed runs, held speed, peak, 100 m time.
From timeseries.npz: roll RMS over the steady sprint (deg); for push runs the push_cmp.py measures (mean over pushes):
roll peak, sideways shift, forward speed dip, settle time (|roll dev| > 3 deg or |vy| > 0.25 m/s).
Usage: delay_cmp.py <dir> <label> [...]"""
import glob
import json
import os
import sys

import numpy as np

D = sys.argv[1]
print("policy   lat push | n fall sc done | held  peak  100 m | rollRMS | roll pk worst | side m | vx dip | settle s")
for lab in sys.argv[2:]:
    for lat in tuple(int(v) for v in os.environ.get("XT_LATS", "0,30").split(",")):
        for pf in (0, 250):
            n = fall = sc = done = 0
            held, peak, tm, rrms, rows, scp = [], [], [], [], [], []
            for p in sorted(glob.glob(f"{D}/{lab}_l{lat}_p{pf}_s*")):
                try:
                    m = json.load(open(f"{p}/metrics.json"))["metrics"]
                    z = np.load(f"{p}/timeseries.npz")
                except Exception:                                  # noqa: BLE001
                    continue
                n += 1
                fall += bool(m.get("fell")); sc += bool(m.get("self_collision")); done += bool(m.get("completed"))
                held.append(float(m.get("vx_held", np.nan))); peak.append(float(m.get("vx_peak", np.nan)))
                if m.get("completed") and m.get("dash_time_s") is not None:
                    tm.append(float(m["dash_time_s"]))
                if "self_contacts" in z.files:
                    scp.append(100.0 * float((z["self_contacts"] > 0).mean()))
                t = z["t"]; dt = float(np.median(np.diff(t)))
                roll = np.degrees(z["roll"])
                st = z["vx"] >= 0.9 * np.nanmax([held[-1], 0.1])
                if st.any():
                    rrms.append(float(np.sqrt(np.mean((roll[st] - roll[st].mean()) ** 2))))
                if pf:
                    push = z["pushing"] > 0
                    for s in np.nonzero(push[1:] & ~push[:-1])[0] + 1:
                        a, b = max(0, s - int(0.5 / dt)), min(len(t), s + int(1.5 / dt))
                        if b - s < int(0.5 / dt):
                            continue
                        pre, post = slice(a, s), slice(s, b)
                        r0, v0 = roll[pre].mean(), z["vx"][pre].mean()
                        bad = (np.abs(roll[post] - r0) > 3.0) | (np.abs(z["vy"][post]) > 0.25)
                        settle = (np.nonzero(bad)[0][-1] + 1) * dt if bad.any() else 0.0
                        rows.append((np.abs(roll[post] - r0).max(), abs(z["py"][b - 1] - z["py"][s]),
                                     v0 - z["vx"][post].min(), settle))
            if not n:
                print(f"{lab:8s} {lat:3d} {pf:4d} | no runs"); continue
            tms = f"{np.mean(tm):6.2f}" if tm else "   -  "
            line = (f"{lab:8s} {lat:3d} {pf:4d} | {n} {fall:4d} {sc:2d} {done:4d} | {np.nanmean(held):5.2f} {np.nanmean(peak):5.2f} {tms} |"
                    f" {np.mean(rrms) if rrms else float('nan'):7.2f} | sc time {np.mean(scp) if scp else float('nan'):5.2f} % |")
            if rows:
                a = np.array(rows); mm = a.mean(0)
                line += f" {mm[0]:7.1f} {a[:, 0].max():5.1f} | {mm[1]:6.2f} | {mm[2]:6.2f} | {mm[3]:6.2f}"
            print(line)
