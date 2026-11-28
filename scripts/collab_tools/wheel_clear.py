"""Validate a cheap same-side wheel surface-clearance approximation against MuJoCo's exact mj_geomDistance (ChatGPT round 10).
Usage: wheel_clear.py <xml> <case dir> [<case dir> ...]
FK from the logged leg joints (base fixed; distances are frame-free). Wheels are cylinders (radius r, half-width h) spinning
about their local axis a. Approximation per side: c = centre difference, a = mean wheel axis, s = |c . a| (axial offset),
p = |c - (c . a) a| (perpendicular); clearance ~ p - 2 r when s < 2 h (rims overlap axially), else
sqrt((p - 2r)_+^2 + (s - 2h)^2) as a lower-bound style fallback. Prints exact min, approx min, and the largest |error|
over steps where the exact clearance is below 30 mm."""
import os
import sys

import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path(sys.argv[1])
d = mujoco.MjData(m)
LEGS, PARTS = ("FL", "FR", "RL", "RR"), ("hip", "thigh", "calf", "wheel")
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in PARTS]
geom = {l: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_wheel_collision") for l in LEGS}
r, h = (float(v) for v in m.geom_size[geom["FL"]][:2])
print(f"wheel cylinder r {r * 1000:.1f} mm, half-width {h * 1000:.1f} mm, geom margin {m.geom_margin[geom['FL']]:.4f}")
fromto = np.zeros(6)


def axis(g):
    return d.geom_xmat[g].reshape(3, 3)[:, 2]          # a cylinder's axis is its local z


def approx(ga, gb):
    c = d.geom_xpos[ga] - d.geom_xpos[gb]
    a = axis(ga) + np.sign(axis(ga) @ axis(gb)) * axis(gb)
    a /= np.linalg.norm(a)
    s = abs(c @ a)
    p = np.linalg.norm(c - (c @ a) * a)
    if s < 2 * h:
        return p - 2 * r
    return float(np.hypot(max(p - 2 * r, 0.0), s - 2 * h))


for case in sys.argv[2:]:
    q = np.load(os.path.join(case, "timeseries.npz"))["jpos"]
    ex, ap = [], []
    for row in q:
        d.qpos[:] = m.qpos0
        d.qpos[adr] = row
        mujoco.mj_kinematics(m, d)
        e = min(mujoco.mj_geomDistance(m, d, geom["FL"], geom["RL"], 0.2, fromto),
                mujoco.mj_geomDistance(m, d, geom["FR"], geom["RR"], 0.2, fromto))
        ex.append(e)
        ap.append(min(approx(geom["FL"], geom["RL"]), approx(geom["FR"], geom["RR"])))
    ex, ap = np.array(ex), np.array(ap)
    near = ex < 0.03
    err = np.abs(ex - ap)[near].max() if near.any() else float("nan")
    print(f"clear {os.path.basename(os.path.dirname(case)) + '/' + os.path.basename(case):36s} exact min "
          f"{ex.min() * 1000:+6.1f} mm  approx min {ap.min() * 1000:+6.1f} mm  max|err| (<30 mm) {err * 1000:5.1f} mm  "
          f"steps <5 mm {int((ex < 0.005).sum())}")
