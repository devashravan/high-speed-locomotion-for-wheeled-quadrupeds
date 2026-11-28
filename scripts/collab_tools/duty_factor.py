"""Duty factor on flat ground from an evaluator run (FK of the logged base pose + joints; a wheel is in contact when its lowest
point is within CONTACT_MM of the floor). Reports per-wheel duty factor, the share of time with 0 / 1 / 2 / 3 / 4 wheels down,
and stride frequency, over the cruise part (from 4 s after command onset) and over the launch (first 2 s).
Usage: duty_factor.py <case dir> [...]"""
import os
import sys

import mujoco
import numpy as np

XML = os.path.expanduser("~/claude_stab/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
CONTACT_MM = 5.0
R = 0.086
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
LEGS, PARTS = ("FL", "FR", "RL", "RR"), ("hip", "thigh", "calf", "wheel")
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in PARTS]
wid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]


def rot(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


for case in sys.argv[1:]:
    z = np.load(os.path.join(case, "timeseries.npz"))
    t = z["t"]
    s = int(np.argmax(z["cmd_vx"] > 0.05))
    down = np.zeros((len(t), 4), dtype=bool)
    q = np.zeros(4)
    for k in range(len(t)):
        mujoco.mju_mat2Quat(q, rot(z["roll"][k], z["pitch"][k], z["yaw"][k]).ravel())
        d.qpos[:3] = (z["px"][k], z["py"][k], z["pz"][k])
        d.qpos[3:7] = q
        d.qpos[adr] = z["jpos"][k]
        mujoco.mj_kinematics(m, d)
        down[k] = [(d.xpos[w][2] - R) * 1000 < CONTACT_MM for w in wid]
    print(f"== {case}")
    for label, mask in (("cruise (onset+4 s on)", t >= t[s] + 4.0), ("launch (first 2 s)", (t >= t[s]) & (t < t[s] + 2.0))):
        dd = down[mask]
        n = dd.sum(axis=1)
        share = [float((n == k).mean()) for k in range(5)]
        fl = dd[:, 0].astype(int)
        lifts = np.flatnonzero(np.diff(fl) == -1)
        freq = (len(lifts) - 1) / (t[mask][lifts[-1]] - t[mask][lifts[0]]) if len(lifts) > 2 else float("nan")
        print(f"  {label:22s} duty FL {dd[:, 0].mean():.2f} FR {dd[:, 1].mean():.2f} RL {dd[:, 2].mean():.2f} "
              f"RR {dd[:, 3].mean():.2f} | wheels down 0/1/2/3/4: " + " ".join(f"{x:.2f}" for x in share)
              + f" | FL stride {freq:.2f} Hz | vx {z['vx'][mask].mean():.2f}")
