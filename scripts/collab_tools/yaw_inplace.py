"""In-place yaw diagnostic (26 Nov, the team lead: at (0, 0, wz) the robot should stay on the spot and turn by LIFTING and
PLACING its legs, not by scrubbing loaded wheels sideways). Judge-style evaluator, measured law, obs-noise 1,
command (0, 0, +-1) for 10 s (no heading hold), friction default and 1.5, noise seeds 0-1.
Per run, last 6 s: yaw rate held, body drift (horizontal distance travelled from t-6 s, and mean |v_xy|), per wheel
from full forward kinematics of the logged base pose + joint angles: share of time LIFTED (centre > r + 15 mm),
lift-offs per second, and SCRUB = mean |sideways speed of the wheel centre| (component along the wheel axle) while it
is on the ground; max roll; falls; self-contacts. Usage (Mars): yaw_inplace.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import math
import os
import subprocess
import sys

import mujoco
import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
XML = os.path.join(RITH, "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
CASES = [("wz+1", ["0", "0", "1"], None), ("wz-1", ["0", "0", "-1"], None), ("wz+1_mu1.5", ["0", "0", "1"], 1.5)]
R_WHEEL, LIFT = 0.086, 0.015
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")]
       for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]


def quat(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2),
                              math.sin(y / 2))
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def run(lab, pol, case, s):
    name, cmd, mu = case
    out = os.path.join(OUT, f"{lab}_{name}_s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "yaw", "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--cmd-vel", *cmd, "--duration", "10",
             "--out", out] + (["--friction", str(mu)] if mu else [])
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(a, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, name, out


def stats(out):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    w = t >= t[-1] - 6.0
    idx = np.nonzero(w)[0]
    pos = np.zeros((len(idx), 4, 3))
    ax = np.zeros((len(idx), 4, 3))
    for k, i in enumerate(idx):
        d.qpos[:] = m.qpos0
        d.qpos[0:3] = [z["px"][i], z["py"][i], z["pz"][i]]
        d.qpos[3:7] = quat(z["roll"][i], z["pitch"][i], z["yaw"][i])
        d.qpos[ADR] = z["jpos"][i]
        mujoco.mj_kinematics(m, d)
        for j, b in enumerate(WB):
            pos[k, j] = d.xpos[b]
            ax[k, j] = d.xmat[b].reshape(3, 3)[:, 1]          # wheel axle = body y axis
    dt = np.diff(t[idx])[:, None, None]
    vel = np.diff(pos, axis=0) / dt
    axh = ax[1:] / np.maximum(np.linalg.norm(ax[1:, :, :2], axis=-1, keepdims=True), 1e-6)
    side = np.abs((vel[..., :2] * axh[..., :2]).sum(-1))
    lifted = pos[..., 2] > R_WHEEL + LIFT
    ground = ~lifted[1:]
    lifts = (np.diff(lifted.astype(int), axis=0) == 1).sum(0) / 6.0
    return dict(wz=float(z["wz"][w].mean()), drift=float(np.hypot(z["px"][idx[-1]] - z["px"][idx[0]],
                                                                    z["py"][idx[-1]] - z["py"][idx[0]])),
                vxy=float(np.hypot(z["vx"][w], z["vy"][w]).mean()), lift=lifted.mean(0), lps=lifts,
                scrub=np.array([side[:, j][ground[:, j]].mean() if ground[:, j].any() else np.nan for j in range(4)]),
                roll=float(np.degrees(np.abs(z["roll"])).max()), fell=float(bool(mt.get("fell"))),
                sc=float(bool(mt.get("self_collision"))))


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(8) as ex:
    res = [f.result() for f in [ex.submit(run, lab, p, c, s) for lab, p in POL.items() for c in CASES for s in (0, 1)]]
rows = {}
for lab, name, out in res:
    try:
        rows.setdefault((lab, name), []).append(stats(out))
    except Exception as e:                                       # noqa: BLE001
        print("failed", out, e)
print("label        case        | wz held | drift 6 s m | |v_xy| | lifted share FL FR RL RR | lifts/s (all) | "
      "scrub m/s on ground (mean of 4) | roll max | falls sc")
for lab in POL:
    for name, _, _ in CASES:
        r = rows.get((lab, name), [])
        if not r:
            continue
        g = lambda k: np.nanmean([x[k] for x in r], axis=0)  # noqa: E731
        lf = g("lift")
        print(f"{lab:12s} {name:11s} | {g('wz'):+.2f}  | {g('drift'):6.2f}      | {g('vxy'):.2f}  | "
              f"{' '.join(f'{100 * v:3.0f}' for v in lf)} %        | {np.sum(g('lps')):5.1f}         | "
              f"{np.nanmean(g('scrub')):.3f}                          | {g('roll'):5.1f}    | "
              f"{sum(x['fell'] for x in r):.0f} {sum(x['sc'] for x in r):.0f}")
