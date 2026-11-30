"""Laptop (30 Nov, organiser on Discord: "an actuator cannot hold peak torque for long"): how long each motor sits near
its PEAK torque in the sprint. From knee_prof.py's physics-rate logs (flat 100 m dash, 25-100 m, flipped law).
Peak = plateau of the organiser's curve: hip / thigh 38.71 N m, knee 77.42 N m, wheel 14 N m. APPLIED torque.
Per motor group (worst leg): share of time at >= 90 % and >= 80 % of peak, the longest unbroken stretch at >= 90 % and
>= 80 %, RMS torque as a share of peak, and the largest torque.   Usage: python peak_hold.py <label> [...]  (KP_SEEDS)"""
import os
import sys

import numpy as np

EV = "D:/inter iit/rith-eval-local/out"
SEEDS = os.environ.get("KP_SEEDS", "0").split()
PEAK = np.array([38.71, 38.71, 77.42, 14.0] * 4)
NAMES = ("hip", "thigh", "knee", "wheel")


def longest(mask, dt):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    a, b = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return float((b - a).max() * dt * 1e3) if len(a) else 0.0


print(f"{'model':9s} {'motor':6s} | time >= 90 % of peak | >= 80 % | longest stretch >= 90 % | >= 80 % | RMS / peak | largest / peak | worst leg")
for lab in sys.argv[1:]:
    rows = {}
    for s in SEEDS:
        p = os.path.join(EV, f"kp_{lab}_s{s}_l0", "sub.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        x = z["base_p"][:, 0]
        x = x - x[0]
        i = np.nonzero((x >= 25) & (x <= 100))[0]
        u = np.abs(z["tau"][i]) / PEAK
        dt = float(z["sim_dt"])
        for j in range(16):
            rows.setdefault(j, []).append([100 * (u[:, j] >= 0.9).mean(), 100 * (u[:, j] >= 0.8).mean(), longest(u[:, j] >= 0.9, dt),
                                           longest(u[:, j] >= 0.8, dt), 100 * np.sqrt((u[:, j] ** 2).mean()), 100 * u[:, j].max()])
    if not rows:
        print(lab, "no logs")
        continue
    R = {j: np.mean(v, axis=0) for j, v in rows.items()}
    for k, nm in enumerate(NAMES):
        js = [4 * leg + k for leg in range(4)]
        w = max(js, key=lambda j: R[j][4])
        v = R[w]
        print(f"{lab:9s} {nm:6s} | {v[0]:18.1f} % | {v[1]:5.1f} % | {v[2]:20.0f} ms | {v[3]:4.0f} ms | {v[4]:8.0f} % | {v[5]:12.0f} % | {('FL', 'FR', 'RL', 'RR')[w // 4]}")
