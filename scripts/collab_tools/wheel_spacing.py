"""Wheel spacing vs the standing pose (the team lead, 24 Nov night: "keep the wheel spacing near the normal standing position,
not too wide, not too close"). FK in the BASE frame (body attitude removed), per evaluator run:
  fore-aft  = same-side front-to-rear wheel-centre distance along base x (left and right),
  track     = left-to-right wheel-centre distance along base y (front pair and rear pair).
Prints the default-pose values (deploy.yaml default joints) and, per run, p5 / median / p95 / min / max over the running
part (t >= onset + 3 s, x <= 100 m) and over the whole run after onset.
Usage: wheel_spacing.py <case dir> [...]"""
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
wid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
if base < 0:
    base = 1


def spacing(q):
    d.qpos[:] = m.qpos0
    d.qpos[adr] = q
    mujoco.mj_kinematics(m, d)
    R = d.xmat[base].reshape(3, 3)
    p = [R.T @ (d.xpos[w] - d.xpos[base]) for w in wid]            # base frame
    fl, fr, rl, rr = p
    return np.array([fl[0] - rl[0], fr[0] - rr[0], fl[1] - fr[1], rl[1] - rr[1]]) * 1000.0


d0 = spacing(DEFAULT)
print(f"default pose (mm): fore-aft L {d0[0]:.0f} R {d0[1]:.0f} | track front {d0[2]:.0f} rear {d0[3]:.0f}")
names = ("fore-aft L", "fore-aft R", "track F", "track R")
for case in sys.argv[1:]:
    z = np.load(os.path.join(case, "timeseries.npz"))
    t, x = z["t"], z["px"] - z["px"][0]
    s = int(np.argmax(z["cmd_vx"] > 0.05))
    S = np.array([spacing(q) for q in z["jpos"]])
    print(f"== {case}")
    for label, sel in (("running (>= 3 s)", (t >= t[s] + 3.0) & (x <= 100)), ("launch 0-3 s", (t >= t[s]) & (t < t[s] + 3.0))):
        if not sel.any():
            continue
        print(f"  {label}")
        for k, nm in enumerate(names):
            v = S[sel, k]
            print(f"    {nm:10s} p5 {np.percentile(v, 5):5.0f}  med {np.median(v):5.0f}  p95 {np.percentile(v, 95):5.0f}  "
                  f"min {v.min():5.0f}  max {v.max():5.0f}   (default {d0[k]:.0f}; median off {np.median(v) - d0[k]:+.0f})")
