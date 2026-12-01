"""Laptop (1 Dec): what limits the acceleration in each speed band of a 100 m dash (launch_prof.py out folders).
Per trunk-speed band, mean over runs:
  acc       mean forward acceleration (m/s2) = band width / time spent in the band
  wheel w   mean |wheel speed| (rad/s) and share of time with a wheel target at the 45 rad/s clip
  F_wheel   forward push of the wheel motors = sum(wheel torque) / r, as a multiple of m x acc (> 1: the legs and
            the rolling resistance take away what the wheels give; < 1: the legs add thrust)
  wsat/lsat share of time the evaluator flags wheel / leg motor saturation
  thigh / knee |torque| p95 (N m), stride Hz (rear-left wheel lift-offs per second), airborne share (all four up)
Usage: python dash_bands.py <label>=<glob of run folders> [...]
"""
import glob
import os
import sys

import mujoco
import numpy as np

EV = r"D:\inter iit\rith-eval-local"
m = mujoco.MjModel.from_xml_path(os.path.join(EV, "xterra_loco", "mjlab", "assets", "dhav1w", "xmls", "dhav1w.xml"))
MASS = float(m.body_subtreemass[1])
R = 0.086
BANDS = [(0, 1), (1, 2), (2, 3), (3, 3.5), (3.5, 4), (4, 4.5), (4.5, 5), (5, 5.5), (5.5, 6), (6, 99)]
W, TH, KN = [3, 7, 11, 15], [1, 5, 9, 13], [2, 6, 10, 14]
print(f"trunk mass incl. legs {MASS:.2f} kg; wheel radius {R} m")
for arg in sys.argv[1:]:
    lab, pat = arg.split("=", 1)
    acc = {b: [] for b in BANDS}
    for d in sorted(glob.glob(pat)):
        f = glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)
        if not f:
            continue
        z = np.load(f[0])
        t, vx, cmd = z["t"], z["vx"], z["cmd_vx"]
        k0 = int(np.argmax(cmd > 0.1))
        dt = float(np.median(np.diff(t)))
        n = max(1, int(round(0.1 / dt)))
        vs = np.convolve(vx, np.ones(n) / n, mode="same")
        tau, jv, act = z["tau"], z["jvel"], z["actions"]
        for b in BANDS:
            # first passage through the band (launch only)
            k1 = int(np.argmax(vs[k0:] >= b[0])) + k0
            k2 = int(np.argmax(vs[k0:] >= b[1])) + k0 if (vs[k0:] >= b[1]).any() else len(vs) - 1
            if k2 <= k1:
                continue
            s = slice(k1, k2)
            tb = t[k2] - t[k1]
            a = (vs[k2] - vs[k1]) / tb
            fw = tau[s][:, W].sum(axis=1).mean() / R
            wtarget = np.abs(act[s][:, W] * 5.0)
            clip = float((wtarget >= 44.5).mean())
            h = z["pz"][s]
            acc[b].append((a, tb, float(np.abs(jv[s][:, W]).mean()), clip, fw / (MASS * max(a, 1e-3)), float(z["wheel_sat"][s].mean()),
                           float(z["leg_sat"][s].mean()), float(np.percentile(np.abs(tau[s][:, TH]), 95)),
                           float(np.percentile(np.abs(tau[s][:, KN]), 95)), float(z["grf_total"][s].mean() / (MASS * 9.81))))
    print(f"== {lab}")
    print("  band m/s  | time s  acc m/s2 | wheel w rad/s  at clip | F_wheel / (m a) | wsat  lsat | thigh p95 knee p95 Nm | GRF / weight")
    for b in BANDS:
        if not acc[b]:
            continue
        x = np.mean(acc[b], axis=0)
        print(f"  {b[0]:>3}-{b[1] if b[1] < 99 else '+':<4}  | {x[1]:5.2f}  {x[0]:5.2f}    |   {x[2]:5.1f}      {100 * x[3]:4.0f} %  |     {x[4]:5.2f}       | "
              f"{x[5]:.2f}  {x[6]:.2f} |   {x[7]:5.1f}    {x[8]:5.1f}     |  {x[9]:.2f}")
