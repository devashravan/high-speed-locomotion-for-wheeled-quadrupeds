"""Arm 20a gate summary (ChatGPT round 16): speed locked, stance fixed. Reads 100 m dash runs (evaluator timeseries).
Per run: 100 m time, cruise (mean vx over 40-100 m), peak (max of the 0.5 s moving mean of vx), standing height at command
onset and launch minimum height (stand + first 2 s), front-thigh deviation p95 while running, flat same-side wheel-centre
distance minimum (FK), duty factor (mean of 4 wheels), flight fraction (no wheel within 5 mm), FL stride frequency.
Usage: stance_gate.py <official dash dir> <noisy dash dir> [...]
Prints the official row, then the noisy mean / min / max over the remaining dirs."""
import os
import sys

import mujoco
import numpy as np

XML = os.path.expanduser("~/claude_stab/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
DEFAULT = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])
R = 0.086
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
LEGS, PARTS = ("FL", "FR", "RL", "RR"), ("hip", "thigh", "calf", "wheel")
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in PARTS]
wid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]


def rot(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def metrics(case):
    z = np.load(os.path.join(case, "timeseries.npz"))
    t, vx, h, x = z["t"], z["vx"], z["height"], z["px"] - z["px"][0]
    s = int(np.argmax(z["cmd_vx"] > 0.05))
    dt = t[1] - t[0]
    hit = np.flatnonzero(x >= 100.0)
    time100 = t[hit[0]] - t[s] if hit.size else np.nan
    cruise_m = (x >= 40) & (x <= 100)
    k = max(int(round(0.5 / dt)), 1)
    smooth = np.convolve(vx, np.ones(k) / k, mode="valid")
    run = (t >= t[s] + 1.0) & (x <= 100)
    down = np.zeros((len(t), 4), dtype=bool)
    gap = np.full(len(t), np.inf)
    q = np.zeros(4)
    for i in np.flatnonzero(t >= t[s]):
        mujoco.mju_mat2Quat(q, rot(z["roll"][i], z["pitch"][i], z["yaw"][i]).ravel())
        d.qpos[:3] = (z["px"][i], z["py"][i], z["pz"][i])
        d.qpos[3:7] = q
        d.qpos[adr] = z["jpos"][i]
        mujoco.mj_kinematics(m, d)
        p = [d.xpos[w].copy() for w in wid]
        down[i] = [(pp[2] - R) * 1000 < 5.0 for pp in p]
        gap[i] = min(np.linalg.norm(p[0] - p[2]), np.linalg.norm(p[1] - p[3]))
    cr = (t >= t[s] + 4.0) & (x <= 100)
    lifts = np.flatnonzero(np.diff(down[cr, 0].astype(int)) == -1)
    tc = t[cr]
    freq = (len(lifts) - 1) / (tc[lifts[-1]] - tc[lifts[0]]) if len(lifts) > 2 else np.nan
    thigh = (z["jpos"][run][:, [1, 5]] - DEFAULT[[1, 5]]).ravel()
    stand_vx = float(np.abs(vx[:s]).mean()) if s > 5 else np.nan
    # Arm 20e (ChatGPT round 24): launch nose dip (pitch + = nose down) and the launch / cruise split of the tuck
    lw = (t >= t[s]) & (t < t[s] + 3.0)
    cw = (t >= t[s] + 3.0) & (x <= 100)
    ft = z["jpos"][:, [1, 5]] - DEFAULT[[1, 5]]
    sm = np.convolve(vx, np.ones(k) / k, mode="same")

    def reach(v):
        i = np.flatnonzero((t >= t[s]) & (sm >= v))
        return float(t[i[0]] - t[s]) if i.size else np.nan

    return {"stand_vx": stand_vx, "time": time100, "cruise": float(vx[cruise_m].mean()) if cruise_m.any() else np.nan,
            "peak": float(smooth.max()), "h_onset": float(h[s]),
            "h_launch": float(h[: s + int(round(2.0 / dt))].min()),
            "thigh_p95": float(np.percentile(thigh, 95)), "gap_min": float(gap[run].min() * 1000),
            "duty": float(down[cr].mean()), "flight": float((~down[cr].any(axis=1)).mean()), "stride_hz": float(freq),
            "dip_deg": float(np.degrees(z["pitch"][lw]).max()),
            "lthigh_p95": float(np.percentile(ft[lw].ravel(), 95)),
            "cthigh_p95": float(np.percentile(ft[cw].ravel(), 95)) if cw.any() else np.nan,
            "cgap_min": float(gap[cw].min() * 1000) if cw.any() else np.nan,
            "t3": reach(3.0), "t4": reach(4.0), "t5": reach(5.0), "t34": reach(4.0) - reach(3.0)}


KEYS = ("stand_vx", "time", "cruise", "peak", "h_onset", "h_launch", "thigh_p95", "gap_min", "duty", "flight", "stride_hz",
        "dip_deg", "lthigh_p95", "cthigh_p95", "cgap_min", "t3", "t4", "t5", "t34")
if __name__ != "__main__":          # imported (arm20g_watch.sh spacing verdict): metrics() only
    sys.argv = sys.argv[:1]
rows = [metrics(c) for c in sys.argv[1:]]
fmt = lambda r: "  ".join(f"{k} {r[k]:.0f}" if k in ("gap_min", "cgap_min") else f"{k} {r[k]:.1f}" if k == "dip_deg"
                          else f"{k} {r[k]:.3f}" for k in KEYS)
if rows:
    print("stance official  " + fmt(rows[0]))
if len(rows) > 1:
    arr = {k: np.array([r[k] for r in rows[1:]]) for k in KEYS}
    print(f"stance noisy n={len(rows) - 1} mean  " + fmt({k: np.nanmean(v) for k, v in arr.items()}))
    print(f"stance noisy min           " + fmt({k: np.nanmin(v) for k, v in arr.items()}))
    print(f"stance noisy max           " + fmt({k: np.nanmax(v) for k, v in arr.items()}))
