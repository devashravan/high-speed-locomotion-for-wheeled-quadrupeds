"""Can the legs shift the wheel footprint under a shifted COM? (Objective C reanalysis, kinematics only.)
Usage: recentre_check.py <standing run dir with timeseries.npz (unloaded)>
Nominal = the mean standing joint pose of that run. For each shift (dx, dy) of ALL four wheel centres in the base
frame (the footprint moves under the payload's COM offset; +x forward, +y left), solve each leg's hip / thigh / calf
by damped least squares on the wheel-body position (height kept), and report the joint angles, their change, the
margin to the nearest travel stop, the residual, and the same-side / left-right wheel-centre distances."""
import os
import sys

import mujoco
import numpy as np

H = os.path.expanduser("~/claude_stab")
m = mujoco.MjModel.from_xml_path(f"{H}/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
JN = [f"{l}_{p}_joint" for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
JID = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JN]
ADR = [m.jnt_qposadr[j] for j in JID]
DOF = [m.jnt_dofadr[j] for j in JID]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
z = np.load(os.path.join(sys.argv[1], "timeseries.npz"))
q0 = z["jpos"][-100:].mean(0)


def fk(q):
    d.qpos[:] = m.qpos0
    d.qpos[ADR] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    return np.array([d.xpos[b].copy() for b in WB])


p0 = fk(q0)
print("nominal standing pose (rad) hip thigh calf per leg:", np.round(q0.reshape(4, 4)[:, :3], 3).tolist())
print("nominal wheel centres in the base frame (m):", np.round(p0 - d.xpos[1], 3).tolist())
jacp = np.zeros((3, m.nv))
for dx, dy in ((0.07, 0.07), (0.07, 0.0), (0.0, 0.07), (0.035, 0.035), (-0.07, -0.07)):
    q = q0.copy()
    for _ in range(200):
        p = fk(q)
        err_all = 0.0
        for k in range(4):
            mujoco.mj_jacBody(m, d, jacp, None, WB[k])
            cols = DOF[4 * k:4 * k + 3]
            J = jacp[:, cols]
            e = p0[k] + np.array([dx, dy, 0.0]) - p[k]
            q[4 * k:4 * k + 3] += J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), e) * 0.5
            err_all = max(err_all, float(np.linalg.norm(e)))
    p = fk(q)
    print(f"--- footprint shift x {dx * 100:+.1f} cm, y {dy * 100:+.1f} cm   (residual {1000 * err_all:.2f} mm)")
    for k, leg in enumerate(LEGS):
        cells = []
        for c, name in enumerate(("hip", "thigh", "calf")):
            j = JID[4 * k + c]
            lo, hi = m.jnt_range[j]
            v = q[4 * k + c]
            cells.append(f"{name} {v:+.3f} (d {v - q0[4 * k + c]:+.3f}, margin {min(v - lo, hi - v):+.3f})")
        print(f"   {leg}: " + "  ".join(cells))
    print(f"   wheel-centre distances mm: FL-RL {1000 * np.linalg.norm(p[0] - p[2]):.1f}  FR-RR {1000 * np.linalg.norm(p[1] - p[3]):.1f}"
          f"  FL-FR {1000 * np.linalg.norm(p[0] - p[1]):.1f}  RL-RR {1000 * np.linalg.norm(p[2] - p[3]):.1f}")
print("RECENTRE_DONE")
