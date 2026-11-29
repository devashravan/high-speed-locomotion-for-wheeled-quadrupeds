"""Stance / posture report for deployability (the team lead, 24 Nov: "legs tucking in too much, not physically deployable";
launch looks splayed). Per run (evaluator timeseries): thigh and calf angles vs the deploy.yaml default pose (front / rear,
p5..p95 and extremes), same-side front-rear wheel-centre distance (FK, min / p5 / median), body height, and the same in the
first 2 s after command onset (launch). Usage: stance_report.py <case dir> [...]"""
import os
import sys

import mujoco
import numpy as np

XML = os.path.expanduser("~/claude_stab/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
DEFAULT = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
LEGS, PARTS = ("FL", "FR", "RL", "RR"), ("hip", "thigh", "calf", "wheel")
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in PARTS]
wid = {l: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS}


def gaps(q):
    out = []
    for row in q:
        d.qpos[:] = m.qpos0
        d.qpos[adr] = row
        mujoco.mj_kinematics(m, d)
        x = {l: d.xpos[wid[l]].copy() for l in LEGS}
        out.append(min(np.linalg.norm(x["FL"] - x["RL"]), np.linalg.norm(x["FR"] - x["RR"])))
    return np.array(out) * 1000


for case in sys.argv[1:]:
    z = np.load(os.path.join(case, "timeseries.npz"))
    q, t, h = z["jpos"], z["t"], z["height"]
    s = int(np.argmax(z["cmd_vx"] > 0.05))
    run = np.arange(len(t)) >= s
    launch = run & (t < t[s] + 2.0)
    dev = q - DEFAULT
    print(f"== {case}")
    for label, mask in (("run", run), ("launch 0-2 s", launch)):
        g = gaps(q[mask])
        parts = []
        for name, cols in (("thigh F", [1, 5]), ("thigh R", [9, 13]), ("calf F", [2, 6]), ("calf R", [10, 14])):
            v = dev[mask][:, cols].ravel()
            parts.append(f"{name} {np.percentile(v, 5):+.2f}..{np.percentile(v, 95):+.2f} (ext {v.min():+.2f}/{v.max():+.2f})")
        print(f"  {label:12s} joint dev vs default (rad): " + " | ".join(parts))
        print(f"  {label:12s} wheel F-R gap mm: min {g.min():.0f} p5 {np.percentile(g, 5):.0f} med {np.median(g):.0f}"
              f"  | body height min {h[mask].min():.3f} med {np.median(h[mask]):.3f} m")
