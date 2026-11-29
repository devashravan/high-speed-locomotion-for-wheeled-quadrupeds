"""Posture numbers for the tuck / nose-dip brief (25 Nov). From a 100 m dash (teammate A's evaluator timeseries), forward
kinematics with the base at the origin: wheel-centre position relative to its thigh pivot (x fore-aft, + = forward; y lateral, +
= outward), same-side fore-aft spacing and rear / front track, in three windows: stand (last 0.5 s before the command),
launch (0-2 s after) and cruise (last 4 s); plus pitch / height in each window and joint-angle means (thigh, calf).
Nominal stand = FK at the default joint angles. Usage: posture_fk.py <xml> <label>=<case dir> [...]"""
import os
import sys

import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path(sys.argv[1])
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
PARTS = ("hip", "thigh", "calf", "wheel")
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in PARTS]
wb = {l: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS}
hb = {l: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_thigh_link") for l in LEGS}
assert min(hb.values()) > 0 and min(wb.values()) > 0, (hb, wb)
OUT = {"FL": 1, "RL": 1, "FR": -1, "RR": -1}


def fk(row=None):
    d.qpos[:] = m.qpos0
    if row is not None:
        d.qpos[adr] = row
    mujoco.mj_kinematics(m, d)
    rel = {l: d.xpos[wb[l]] - d.xpos[hb[l]] for l in LEGS}
    w = {l: d.xpos[wb[l]].copy() for l in LEGS}
    return {
        "fx": (rel["FL"][0] + rel["FR"][0]) / 2, "rx": (rel["RL"][0] + rel["RR"][0]) / 2,
        "fy": (rel["FL"][1] * OUT["FL"] + rel["FR"][1] * OUT["FR"]) / 2,
        "ry": (rel["RL"][1] * OUT["RL"] + rel["RR"][1] * OUT["RR"]) / 2,
        "side": (np.linalg.norm(w["FL"] - w["RL"]) + np.linalg.norm(w["FR"] - w["RR"])) / 2,
        "ftrack": abs(w["FL"][1] - w["FR"][1]), "rtrack": abs(w["RL"][1] - w["RR"][1]),
    }


def summ(rows, z, sel, jp):
    f = [fk(r) for r in rows[sel][::2]]
    o = {k: 1000 * float(np.mean([x[k] for x in f])) for k in f[0]}
    o["pitch"] = float(np.degrees(z["pitch"][sel]).mean())
    o["pitch_max"] = float(np.degrees(z["pitch"][sel]).max())
    o["h"] = float(z["height"][sel].mean())
    o["thigh"] = float(np.degrees(jp[sel][:, [1, 5, 9, 13]]).mean())
    o["calf"] = float(np.degrees(jp[sel][:, [2, 6, 10, 14]]).mean())
    o["fthigh"] = float(np.degrees(jp[sel][:, [1, 5]]).mean())
    o["rthigh"] = float(np.degrees(jp[sel][:, [9, 13]]).mean())
    return o


nom = {k: 1000 * v for k, v in fk().items()}
print("nominal stand (qpos0): " + "  ".join(f"{k} {v:.0f}" for k, v in nom.items()) + "  (mm)")
hdr = ("fx", "rx", "fy", "ry", "side", "ftrack", "rtrack", "pitch", "pitch_max", "h", "fthigh", "rthigh", "calf")
print(f"{'label':10s} {'window':7s} " + " ".join(f"{k:>9s}" for k in hdr))
for arg in sys.argv[2:]:
    lab, case = arg.split("=", 1)
    z = np.load(os.path.join(case, "timeseries.npz"))
    t, cv, jp = z["t"], z["cmd_vx"], z["jpos"]
    t0 = t[np.nonzero(cv > 0.1)[0][0]]
    wins = {"stand": (t >= t0 - 0.5) & (t < t0), "launch": (t >= t0) & (t < t0 + 2.0), "cruise": t >= t[-1] - 4.0}
    for wn, sel in wins.items():
        o = summ(jp, z, sel, jp)
        print(f"{lab:10s} {wn:7s} " + " ".join(f"{o[k]:9.1f}" if k in ("pitch", "pitch_max", "fthigh", "rthigh", "calf")
                                               else f"{o[k]:9.3f}" if k == "h" else f"{o[k]:9.0f}" for k in hdr))
