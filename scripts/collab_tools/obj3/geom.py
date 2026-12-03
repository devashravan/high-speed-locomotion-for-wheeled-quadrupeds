"""Objective 3 (autopilot): leg geometry at the default pose. Wheel / hip / thigh body positions in the base frame,
lateral wheel-to-hip and fore-aft wheel-to-thigh offsets, and the 2x2 leg Jacobian (wheel x, z vs thigh, calf) used by
the fore-aft shift operator: joint offsets that move the wheel along body x at constant height."""
import numpy as np
import mujoco

XML = r"D:\inter iit\rith-eval-local\xterra_loco\mjlab\assets\dhav1w\xmls\dhav1w.xml"
m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
wid = [bid(f"{l}_wheel") for l in LEGS]; hid = [bid(f"{l}_hip_link") for l in LEGS]; tid = [bid(f"{l}_thigh_link") for l in LEGS]
D = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])


def fk(q):
    d.qpos[:] = m.qpos0; d.qpos[adr] = q; mujoco.mj_kinematics(m, d)
    R = d.xmat[1].reshape(3, 3); b = d.xpos[1]
    f = lambda ids: np.array([R.T @ (d.xpos[i] - b) for i in ids])
    return f(wid), f(hid), f(tid)


if __name__ == "__main__":
    W, Hh, T = fk(D)
    print("wheel xyz mm", (W * 1000).round(1).tolist())
    print("hip body xyz mm", (Hh * 1000).round(1).tolist())
    print("thigh body xyz mm", (T * 1000).round(1).tolist())
    print("wheel - hip lateral y mm", ((W - Hh)[:, 1] * 1000).round(1).tolist())
    print("wheel - thigh fore-aft x mm", ((W - T)[:, 0] * 1000).round(1).tolist())
    e = 1e-4
    for name, i in (("front", 0), ("rear", 2)):
        J = np.zeros((2, 2))
        for k, j in enumerate((4 * i + 1, 4 * i + 2)):
            q = D.copy(); q[j] += e
            Wp, _, _ = fk(q); J[:, k] = (Wp - W)[i][[0, 2]] / e
        dq = np.linalg.solve(J, np.array([0.01, 0.0]))
        print(name, "J rows (x, z) cols (thigh, calf):", J.round(3).tolist(), " dq for wheel +10 mm forward at fixed height:", dq.round(4).tolist())
    for h in (0.02, -0.02):
        q = D.copy(); q[0] = h
        Wp, _, _ = fk(q); print("FL hip", h, "rad -> wheel y shift mm", round((Wp - W)[0, 1] * 1000, 1), "z", round((Wp - W)[0, 2] * 1000, 1))
