"""Summary for the wheel-offset wrapper test. Usage: ow_sum.py <speed/ow dir>
Per label (policy + wrapper) and case: per-seed verdict@distance (ok / fell / self / body / dnf), and means over the
seeds of: entry speed at the first bar (bars start 4 m after the origin), the STEADY window's (progress 10-20 m, else
from 1.5 s to 1 s before the event) whole-robot COM minus wheel-centroid offset x / y in the heading frame (mm), front
share of the vertical wheel load, the four wheels' load (N, FL FR RL RR), and the run's minimum same-side wheel-centre
distance (mm, FK). Standing cases: the last 3 s."""
import glob
import json
import os
import sys
from collections import defaultdict

import mujoco
import numpy as np

H = os.path.expanduser("~/claude_stab")
m = mujoco.MjModel.from_xml_path(f"{H}/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")]
       for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]


def min_gap(q):
    g = np.inf
    for row in q[::2]:
        d.qpos[:] = m.qpos0
        d.qpos[ADR] = row
        mujoco.mj_kinematics(m, d)
        x = [d.xpos[b] for b in WB]
        g = min(g, np.linalg.norm(x[0] - x[2]), np.linalg.norm(x[1] - x[3]))
    return 1000 * g


def one(p):
    me = json.load(open(f"{p}/metrics.json"))["metrics"]
    z = np.load(f"{p}/timeseries.npz")
    t, prog = z["t"], z["progress"]
    n = min(len(t), len(z["wheel_force_w"]), len(z["wheel_pos_w"]), len(z["com_w"]))
    stand = "stand" in os.path.basename(p)
    v = "fell" if me.get("fell") else "self" if me.get("self_collision") else "body" if me.get("body_contact") else \
        "ok" if (me.get("completed") or stand) else "dnf"
    if v == "self" and z["self_contacts"].any():
        i = int(np.argmax(z["self_contacts"] > 0))
    elif v == "body" and z["body_contacts"].any():
        i = int(np.argmax(z["body_contacts"] > 0))
    else:
        i = n - 2
    idx = np.arange(n)
    if stand:
        sel = t[:n] >= t[n - 1] - 3.0
    else:
        sel = (prog[:n] >= 10) & (prog[:n] <= 20) & (idx < i - 50)
        if sel.sum() < 25:
            sel = (t[:n] >= t[0] + 1.5) & (idx < i - 50)
    r = dict(v=v, dist=float(prog[min(i, n - 1)]), peak=float(me.get("vx_peak") or np.nan))
    if sel.sum() >= 5:
        s = np.flatnonzero(sel)
        fz = np.abs(z["wheel_force_w"][s][..., 2])
        off = z["com_w"][s][:, :2] - z["wheel_pos_w"][s][..., :2].mean(1)
        yaw = z["yaw"][s]
        r["ox"] = float(1000 * (off[:, 0] * np.cos(yaw) + off[:, 1] * np.sin(yaw)).mean())
        r["oy"] = float(1000 * (-off[:, 0] * np.sin(yaw) + off[:, 1] * np.cos(yaw)).mean())
        r["fz"] = fz.mean(0)
        r["front"] = float(fz[:, :2].sum() / max(fz.sum(), 1e-9))
        r["pitch"] = float(np.degrees(z["pitch"][s]).mean())
        r["pz"] = float(z["pz"][s].mean())
    first_bar = 7.0 if "_ru6" in p else 4.0                           # bars start at run-up + 1 m (default run-up 3)
    k1 = np.nonzero(z["px"][:n] >= first_bar)[0]
    r["vb1"] = float(z["vx"][k1[0]]) if (k1.size and not stand) else np.nan
    run = t[:n] >= t[0] + 1.0
    r["gap"] = min_gap(z["jpos"][:n][run]) if run.any() else np.nan
    return r


root = sys.argv[1]
rows = defaultdict(dict)
for p in sorted(glob.glob(f"{root}/*/*__*")):
    if os.path.isdir(p) and os.path.exists(f"{p}/timeseries.npz") and os.path.exists(f"{p}/metrics.json"):
        lab, name = os.path.basename(os.path.dirname(p)), os.path.basename(p)
        parts = name.split("__")
        case = "__".join(parts[:-1]) if parts[-1].startswith("s") and parts[-1][1:].isdigit() else name
        try:
            rows[(lab, case)][name] = one(p)
        except Exception as e:                                           # noqa: BLE001
            print("ERR", lab, name, type(e).__name__, e)
print("label                case               | per-seed result          | vb1  | COM-footprint x / y mm | front % | Fz FL FR RL RR      | pitch deg | height | gap mm")
for (lab, case), rs in sorted(rows.items()):
    v = list(rs.values())
    res = " ".join(f"{x['v']}@{x['dist']:.0f}" for x in v)
    ok = sum(x["v"] == "ok" for x in v)
    mean = lambda k: float(np.nanmean([x[k] for x in v if k in x])) if any(k in x for x in v) else float("nan")  # noqa: E731
    fz = np.mean([x["fz"] for x in v if "fz" in x], axis=0) if any("fz" in x for x in v) else [np.nan] * 4
    print(f"{lab:20s} {case:18s} | {ok}/{len(v)} {res:22s} | {mean('vb1'):4.2f} | {mean('ox'):+6.0f} / {mean('oy'):+5.0f}        | {100 * mean('front'):5.1f}   | "
          + " ".join(f"{f:4.0f}" for f in fz) + f" | {mean('pitch'):+6.1f}    | {mean('pz'):5.3f}  | {np.nanmin([x['gap'] for x in v]):6.1f}"
          + f" | peak {mean('peak'):5.3f} min {np.nanmin([x['peak'] for x in v]):5.3f}")
print("OWSUM_DONE")
