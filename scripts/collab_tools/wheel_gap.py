"""Same-side front-rear wheel gap from logged joint angles (ChatGPT round 10 prep).
Usage: wheel_gap.py <xml> <case dir> [<case dir> ...]
For each case: forward kinematics of the MJCF with the base fixed at the origin and the logged leg joints (deploy order
FL FR RL RR x hip/thigh/calf/wheel), then d = 3-D distance between the FL and RL wheel centres (left) and FR and RR (right). Prints min / 1st / 5th / 50th percentile of min(d_left, d_right) in mm. Wheel radius 86 mm: centres closer than
172 mm can touch."""
import os
import sys

import mujoco
import numpy as np

xml = sys.argv[1]
m = mujoco.MjModel.from_xml_path(xml)
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
PARTS = ("hip", "thigh", "calf", "wheel")
adr = []
for leg in LEGS:
    for part in PARTS:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_{part}_joint")
        assert j >= 0, f"{leg}_{part}_joint"
        adr.append(m.jnt_qposadr[j])
wheel = {leg: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel") for leg in LEGS}
assert all(v >= 0 for v in wheel.values()), wheel
for case in sys.argv[2:]:
    q = np.load(os.path.join(case, "timeseries.npz"))["jpos"]
    gaps = []
    for row in q:
        d.qpos[:] = m.qpos0
        d.qpos[adr] = row
        mujoco.mj_kinematics(m, d)
        x = {leg: d.xpos[wheel[leg]].copy() for leg in LEGS}
        gaps.append(min(np.linalg.norm(x["FL"] - x["RL"]), np.linalg.norm(x["FR"] - x["RR"])))
    g = np.array(gaps) * 1000
    print(f"gap {os.path.basename(os.path.dirname(case)) + '/' + os.path.basename(case):40s} min {g.min():6.1f}  p1 "
          f"{np.percentile(g, 1):6.1f}  p5 {np.percentile(g, 5):6.1f}  p50 {np.percentile(g, 50):6.1f} mm")
