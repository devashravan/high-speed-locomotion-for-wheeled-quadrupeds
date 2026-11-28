"""Check leg kinematics conventions on the evaluator XML (26 Nov, stepping teacher): wheel-centre position in the base
frame at the default pose, and its change for +0.05 rad on hip / thigh / calf of each leg."""
import os

import mujoco
import numpy as np

XML = os.path.expanduser("~/claude_stab/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
DEF = {"FL": (0.0, 0.65, -1.44), "FR": (0.0, 0.65, -1.44), "RL": (0.0, 0.87, -1.37528), "RR": (0.0, 0.87, -1.37528)}


def pose(extra=None):
    d.qpos[:] = m.qpos0
    d.qpos[0:3] = [0, 0, 0.5]
    d.qpos[3:7] = [1, 0, 0, 0]
    for l in LEGS:
        for p, v in zip(("hip", "thigh", "calf"), DEF[l]):
            a = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")]
            d.qpos[a] = v + (extra.get((l, p), 0.0) if extra else 0.0)
    mujoco.mj_kinematics(m, d)
    return {l: d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel")] - np.array([0, 0, 0.5]) for l in LEGS}


p0 = pose()
for l in LEGS:
    print(l, "wheel centre (base frame)", np.round(p0[l], 4))
    th = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_thigh_joint")]
    for p in ("hip", "thigh", "calf"):
        dp = pose({(l, p): 0.05})[l] - p0[l]
        print(f"   +0.05 {p:5s} -> d(x, y, z) mm {np.round(1000 * dp, 1)}")
for l in LEGS:
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_hip_joint")
    print(l, "hip range", m.jnt_range[j], "thigh", m.jnt_range[j + 1], "calf", m.jnt_range[j + 2])
