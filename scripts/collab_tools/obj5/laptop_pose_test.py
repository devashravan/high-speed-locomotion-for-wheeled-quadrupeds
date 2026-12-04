"""Laptop control for mars_pose_test.py: same two poses on the EVALUATOR's robot XML (rith-eval-local), robot in the
air, mj_forward, robot-robot contacts. Also sweeps the RL calf angle at the contact pose's thigh to find where the
calf-hip contact starts. Usage: python laptop_pose_test.py [xml]"""
import sys
import numpy as np
import mujoco

XML = sys.argv[1] if len(sys.argv) > 1 else r"D:\inter iit\rith-eval-local\xterra_loco\mjlab\assets\dhav1w\xmls\dhav1w.xml"
POSES = {
    "contact_t9.172": [0.1290, 1.1677, -1.9930, 0.0, 0.2082, 0.8662, -1.7672, 0.0, -0.2465, 1.6411, -2.8537, 0.0,
                       0.0877, 1.4359, -1.2350, 0.0],
    "clear_t9.05": [-0.0816, 0.8619, -1.7598, 0.0, -0.0188, 1.0293, -2.0411, 0.0, -0.0939, 1.4125, -1.2207, 0.0,
                    -0.0237, 1.2926, -1.7387, 0.0],
}
JN = [f"{l}_{j}" for l in ("FL", "FR", "RL", "RR") for j in ("hip_joint", "thigh_joint", "calf_joint", "wheel_joint")]
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
jid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JN}
print("xml", XML, "ngeom", m.ngeom, "nexclude", m.nexclude)
for nm in ("RL_calf_collision3", "RL_hip_collision"):
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
    print(f"  {nm}: type {m.geom_type[g]} size {np.round(m.geom_size[g], 4)} pos {np.round(m.geom_pos[g], 4)}"
          f" contype {m.geom_contype[g]} conaffinity {m.geom_conaffinity[g]} margin {m.geom_margin[g]}")


def pose(q):
    mujoco.mj_resetData(m, d)
    if free:
        a = m.jnt_qposadr[free[0]]
        d.qpos[a:a + 7] = [0.0, 0.0, 1.5, 1.0, 0.0, 0.0, 0.0]
    for n, v in zip(JN, q):
        d.qpos[m.jnt_qposadr[jid[n]]] = v
    mujoco.mj_forward(m, d)
    return [(gname(c.geom1), gname(c.geom2), c.dist) for c in d.contact[:d.ncon]]


for pname, q in POSES.items():
    cs = pose(q)
    print(f"== {pname}: ncon {len(cs)}", [(a, b, round(1000 * dd, 2)) for a, b, dd in cs])
q = list(POSES["contact_t9.172"])
for calf in (-2.70, -2.75, -2.80, -2.85, -2.90):
    q[10] = calf
    cs = [c for c in pose(q) if "RL_calf" in c[0] + c[1] and "RL_hip" in c[0] + c[1]]
    print(f"   RL calf {calf:+.2f} thigh {q[9]:+.3f}: {[(a, b, round(1000 * dd, 2)) for a, b, dd in cs]}")
