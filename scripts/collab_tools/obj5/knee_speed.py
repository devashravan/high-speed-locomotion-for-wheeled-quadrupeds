"""Rear-knee speed against the knee's no-load speed during the dash (timeseries.npz, policy rate).
Reports, per run: max |calf dq| (flexing = negative), share of dash steps with |dq| > 11.4 / 12.2 / 13, the same for
the rear thigh, and the front calves for reference. Usage: python knee_speed.py <run dir> [...]"""
import os, sys
import numpy as np
for d in sys.argv[1:]:
    z = np.load(os.path.join(d, "timeseries.npz"))
    k0 = int(np.argmax(z["cmd_vx"] > 0.1))
    jv = z["jvel"][k0:]
    rc = jv[:, [10, 14]]; fc = jv[:, [2, 6]]; rt = jv[:, [9, 13]]
    sh = lambda x, v: 100.0 * float((np.abs(x) > v).any(axis=1).mean())
    print(f"{d:45s} rear calf min {rc.min():+6.1f} max {rc.max():+6.1f} | >11.4 {sh(rc, 11.4):5.1f}% >12.2 {sh(rc, 12.2):5.1f}%"
          f" >13 {sh(rc, 13.0):5.1f}% | front calf >12.2 {sh(fc, 12.2):5.1f}% | rear thigh max |dq| {np.abs(rt).max():5.1f}")
