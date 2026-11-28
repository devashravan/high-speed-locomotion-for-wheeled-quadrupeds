"""Step-by-step launch trace with wheel forces (runs made with XT_EVAL_WHEEL_LOG=1): pitch, pitch rate, nose-down contact
moment about the whole-body COM (Nm), front / rear vertical load, total traction, forward speed, height, front / rear
thigh and calf angles, front / rear wheel speed. Usage: launch_wheelforce_trace.py <run_dir> [steps=70]"""
import json
import os
import sys

import numpy as np

run = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 70
z = np.load(os.path.join(run, "timeseries.npz"))
meta = json.load(open(os.path.join(run, "metrics.json")))
t, pitch = z["t"], z["pitch"]
F = -z["wheel_force_w"]
P = z["wheel_pos_w"].copy()
P[:, :, 2] -= 0.086
C, Rb = z["com_w"], z["base_rot"]
md = np.einsum("ti,ti->t", np.cross(P - C[:, None, :], F).sum(1), Rb[:, :, 1])
k0 = int(np.argmax(z["cmd_vx"] > 0.1))
jp, jv, vx, h = z["jpos"], z["jvel"], z["vx"], z["height"]
print("  dt  pitch  prate  Mdown  Ffront  Frear  Fxtot    vx     h  thighF thighR  calfF  calfR  wheelF wheelR")
for k in range(max(k0 - 2, 1), min(k0 + n, len(t) - 1), 2):
    pr = (pitch[k + 1] - pitch[k - 1]) / (t[k + 1] - t[k - 1])
    print(f"{t[k] - t[k0]:5.2f} {np.degrees(pitch[k]):6.1f} {np.degrees(pr):6.0f} {md[k]:6.1f} {F[k, :2, 2].sum():7.0f}"
          f" {F[k, 2:, 2].sum():6.0f} {F[k, :, 0].sum():6.0f} {vx[k]:5.2f} {h[k]:.3f} {jp[k, 1]:6.2f} {jp[k, 9]:6.2f}"
          f" {jp[k, 2]:6.2f} {jp[k, 10]:6.2f} {jv[k, 3]:7.1f} {jv[k, 11]:6.1f}")
