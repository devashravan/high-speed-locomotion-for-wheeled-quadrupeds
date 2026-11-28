"""Longitudinal wheel slip at the contact point during sprint cruise (26 Nov, ChatGPT Round 96 item C: are the rear wheels,
down 65-70 % of the time at a rim limit of 3.44 m/s, braking the body?). Reconstructs qpos / qvel from the logged
timeseries (base position, roll / pitch / yaw, body vx / vy, finite-difference vz and roll / pitch rates, logged wz, joint
positions and velocities), runs MuJoCo kinematics, and evaluates the velocity of the material point of each wheel at its
lowest point (centre - r z_world). Forward slip = that velocity along the wheel's rolling direction: > 0 means the
contact point slides forward over the ground = the ground pushes it BACKWARD (braking). Reported per wheel while the
wheel is down (FK), cruise window vx >= 0.9 held: mean forward slip, share of down-samples with slip > +0.3 m/s, and the
mean rim speed of the wheel relative to the ground motion (|omega_abs| R) vs the body speed.
Usage: slip_audit.py <run dir> [...]"""
import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from yaw_gate import ADR, LEGS, R_WHEEL, WB, d, m, quat  # noqa: E402

DADR = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")]
        for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
jacp = np.zeros((3, m.nv))
for path in sys.argv[1:]:
    z = np.load(os.path.join(path, "timeseries.npz"))
    t, vx = z["t"], z["vx"]
    held = np.median(vx[vx > 0.8 * vx.max()])
    idx = np.nonzero(vx >= 0.9 * held)[0]
    idx = idx[(idx > 0) & (idx < len(t) - 1)]
    dt = np.gradient(t)
    droll, dpitch, dpz = np.gradient(z["roll"]) / dt, np.gradient(z["pitch"]) / dt, np.gradient(z["pz"]) / dt
    slip = {k: [] for k in range(4)}
    rim = {k: [] for k in range(4)}
    for i in idx:
        d.qpos[:] = m.qpos0
        d.qpos[0:3] = [z["px"][i], z["py"][i], z["pz"][i]]
        d.qpos[3:7] = quat(z["roll"][i], z["pitch"][i], z["yaw"][i])
        d.qpos[ADR] = z["jpos"][i]
        mujoco.mj_kinematics(m, d)
        Rb = d.xmat[1].reshape(3, 3)                               # base body (id 1)
        d.qvel[:] = 0
        d.qvel[0:3] = Rb @ np.array([z["vx"][i], z["vy"][i], 0.0]) + np.array([0, 0, dpz[i]])
        d.qvel[3:6] = [droll[i], dpitch[i], z["wz"][i]]
        d.qvel[DADR] = z["jvel"][i]
        mujoco.mj_comPos(m, d)
        for j, b in enumerate(WB):
            c = d.xpos[b].copy()
            if c[2] - R_WHEEL > 0.015:
                continue
            p = c - np.array([0, 0, R_WHEEL])
            mujoco.mj_jac(m, d, jacp, None, p, b)
            vp = jacp @ d.qvel
            axle = d.xmat[b].reshape(3, 3)[:, 1]
            fwd = np.cross(axle, [0, 0, 1.0])
            fwd /= max(np.linalg.norm(fwd), 1e-6)
            if fwd @ (Rb[:, 0]) < 0:
                fwd = -fwd
            mujoco.mj_jac(m, d, jacp, None, c, b)
            vc = jacp @ d.qvel
            slip[j].append(float(vp @ fwd))
            rim[j].append(float((vc - vp) @ fwd))
    line = [f"{os.path.basename(path)} held {held:.2f} |"]
    for j, leg in enumerate(LEGS):
        s = np.array(slip[j])
        r = np.array(rim[j])
        line.append(f"{leg}: slip {s.mean():+.2f} m/s, >+0.3 {100 * (s > 0.3).mean():3.0f} %, rim {r.mean():.2f}")
    print("  ".join(line))
