"""Mars side (28 Nov): the STANDING reference of the stance numbers tools/posture_audit.py prints, by forward kinematics
at the default joint pose of a package's deploy.yaml (hips 0): front / rear wheel centre minus its hip (fore-aft, mm,
negative = wheel behind the hip), same-side front-to-rear wheel spacing, left-right track per axle, same-side
wheel-centre distance. Usage: stand_ref.py <deploy.yaml>"""
import os
import sys

import mujoco
import numpy as np
import yaml

H = os.path.expanduser("~/claude_stab")
m = mujoco.MjModel.from_xml_path(f"{H}/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
d = mujoco.MjData(m)
cfg = yaml.safe_load(open(sys.argv[1]))
names, q0 = cfg["joint_names"], np.asarray(cfg["default_joint_pos"], dtype=float)
LEGS = ("FL", "FR", "RL", "RR")
d.qpos[:] = m.qpos0
for n, q in zip(names, q0):
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = q
mujoco.mj_kinematics(m, d)
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
HB = [int(m.body_parentid[m.body_parentid[b]]) for b in WB]
R, p = d.xmat[1].reshape(3, 3), d.xpos[1]
W = np.array([R.T @ (d.xpos[b] - p) for b in WB])
Hh = np.array([R.T @ (d.xpos[b] - p) for b in HB])
print("STANDING reference (default pose of the deploy file, hips 0):")
print(f"  front wheel minus hip {1000 * (W[:2, 0] - Hh[:2, 0]).mean():+.0f} mm, rear wheel minus hip "
      f"{1000 * (W[2:, 0] - Hh[2:, 0]).mean():+.0f} mm")
print(f"  same-side fore-aft spacing {1000 * (W[0, 0] - W[2, 0]):.0f} mm, track front {1000 * (W[0, 1] - W[1, 1]):.0f} "
      f"rear {1000 * (W[2, 1] - W[3, 1]):.0f} mm, same-side wheel distance {1000 * np.linalg.norm(W[0] - W[2]):.0f} mm")
print("  default joint pose (hip thigh calf per leg): " + " | ".join(
    " ".join(f"{q0[names.index(f'{l}_{j}_joint')]:+.2f}" for j in ("hip", "thigh", "calf")) for l in LEGS))
