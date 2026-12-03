"""Objective 4 mechanism check (autopilot, Codex 232): in drifting-delay traces, find where the same-side front-rear
wheel distance collapses (FK on the logged joints, base fixed) and print the delay history around it.
Usage: python diag_drift.py <trace dir> [...]"""
import glob, json, os, sys
import numpy as np
import mujoco

XML = r"D:\inter iit\rith-eval-local\xterra_loco\mjlab\assets\dhav1w\xmls\dhav1w.xml"
m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
L = ("FL", "FR", "RL", "RR")
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in L for p in ("hip", "thigh", "calf", "wheel")]
wid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in L]


def gaps(q):
    out = np.zeros((len(q), 2))
    for i, row in enumerate(q):
        d.qpos[:] = m.qpos0; d.qpos[adr] = row; mujoco.mj_kinematics(m, d)
        out[i, 0] = np.linalg.norm(d.xpos[wid[0]] - d.xpos[wid[2]]); out[i, 1] = np.linalg.norm(d.xpos[wid[1]] - d.xpos[wid[3]])
    return 1000 * out


for run in sys.argv[1:]:
    f = glob.glob(os.path.join(run, "**", "timeseries.npz"), recursive=True)
    if not f:
        continue
    z = dict(np.load(f[0])); t = z["t"]; lat = z["latency_ms"]
    g = gaps(z["jpos"]); gm = g.min(1)
    sc = z["self_contacts"] > 0
    print(f"\n== {os.path.relpath(run)}: min gap {gm.min():.0f} mm at t {t[gm.argmin()]:.2f}; self-contact ticks {int(sc.sum())}"
          f"{'' if not sc.any() else f', first at t {t[sc][0]:.2f}'}; delay changes {int((np.diff(lat) != 0).sum())}")
    k0 = int(np.argmax(sc)) if sc.any() else int(gm.argmin())
    lo = max(0, k0 - 25); hi = min(len(t), k0 + 5)
    print("   t      delay  gap L/R mm   vx    cmd   (rows: 20 ms each, the event at '<')")
    for k in range(lo, hi):
        mark = "<" if k == k0 else " "
        chg = "*" if k > 0 and lat[k] != lat[k - 1] else " "
        print(f"   {t[k]:6.2f} {lat[k]:5.1f}{chg} {g[k, 0]:5.0f} / {g[k, 1]:5.0f}  {z['vx'][k]:5.2f} {z['cmd_vx'][k]:5.2f} {mark}")
    # statistics over the whole run: gap minimum in the 0.3 s after a delay drop vs a delay rise
    drops = [i for i in range(1, len(lat)) if lat[i] < lat[i - 1] - 5]
    rises = [i for i in range(1, len(lat)) if lat[i] > lat[i - 1] + 5]
    w = 15
    f_ = lambda ids: np.mean([gm[i:i + w].min() for i in ids if i + w < len(gm)]) if ids else float("nan")
    base = np.mean([gm[i:i + w].min() for i in range(0, len(gm) - w, w)])
    print(f"   mean of min gap in the 0.3 s after a delay DROP {f_(drops):.0f} mm (n {len(drops)}), after a RISE {f_(rises):.0f} mm (n {len(rises)}), any 0.3 s window {base:.0f} mm")
