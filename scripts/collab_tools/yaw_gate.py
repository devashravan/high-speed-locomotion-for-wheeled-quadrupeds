"""Turn-in-place gate (26 Nov, Arm21Y; ChatGPT Round 92 gates). Judge-style evaluator, measured law, obs-noise 1,
command (0, 0, wz) for 10 s (no heading hold), noise seeds 0-1; cases wz +-1, +-0.5, and +1 / +0.5 at friction 1.5.
Per run, last 6 s (window start = the spot):
  yaw %        mean achieved yaw rate / command
  disp final   horizontal distance from the spot at the end;  disp max  largest distance from the spot
  |v_xy|       mean trunk horizontal speed
  lift share   per wheel FL FR RL RR, wheel centre > r + 15 mm (full forward kinematics of base pose + joints)
  steps/s      lift-offs per second per wheel whose swing reaches >= 30 mm above the ground (productive height)
  scrub        mean |sideways speed of the wheel centre along its axle| while on the ground
  roll max, falls, self-contacts
Gate (Round 92): yaw >= 85 %, disp final <= 0.15, max <= 0.20, |v_xy| <= 0.05, scrub <= 0.05, roll <= 5, 0 / 0.
Usage (Mars): yaw_gate.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import math
import os
import subprocess
import sys

import mujoco
import numpy as np

OUT = os.path.abspath(sys.argv[1]) if __name__ == "__main__" else None
POL = dict(a.split("=", 1) for a in sys.argv[2:]) if __name__ == "__main__" else {}
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
XML = os.path.join(RITH, "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
CASES = [("wz+1", 1.0, None), ("wz-1", -1.0, None), ("wz+0.5", 0.5, None), ("wz-0.5", -0.5, None),
         ("wz+1_mu1.5", 1.0, 1.5), ("wz+0.5_mu1.5", 0.5, 1.5)]
R_WHEEL, LIFT, STEP_H = 0.086, 0.015, 0.030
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
    name, wz, mu = case
    out = os.path.join(OUT, f"{lab}_{name}_s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "yaw", "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--cmd-vel", "0", "0", str(wz),
             "--duration", "10", "--out", out] + (["--friction", str(mu)] if mu else [])
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(a, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, case, out


def wheel_tracks(z, idx):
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
            ax[k, j] = d.xmat[b].reshape(3, 3)[:, 1]
    return pos, ax


def stats(out, wz_cmd):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    w = t >= t[-1] - 6.0
    idx = np.nonzero(w)[0]
    pos, ax = wheel_tracks(z, idx)
    dt = np.diff(t[idx])[:, None, None]
    vel = np.diff(pos, axis=0) / dt
    axh = ax[1:] / np.maximum(np.linalg.norm(ax[1:, :, :2], axis=-1, keepdims=True), 1e-6)
    side = np.abs((vel[..., :2] * axh[..., :2]).sum(-1))
    h = pos[..., 2] - R_WHEEL
    lifted = h > LIFT
    ground = ~lifted[1:]
    steps = np.zeros(4)
    for j in range(4):
        up = np.nonzero(np.diff(lifted[:, j].astype(int)) == 1)[0]
        dn = np.nonzero(np.diff(lifted[:, j].astype(int)) == -1)[0]
        for u in up:
            e = dn[dn > u]
            end = e[0] + 1 if e.size else len(h)
            steps[j] += float(h[u:end, j].max() >= STEP_H)
    x0, y0 = z["px"][idx[0]], z["py"][idx[0]]
    r = np.hypot(z["px"][idx] - x0, z["py"][idx] - y0)
    return dict(yaw=float(z["wz"][w].mean() / wz_cmd), dfin=float(r[-1]), dmax=float(r.max()),
                vxy=float(np.hypot(z["vx"][w], z["vy"][w]).mean()), lift=lifted.mean(0), sps=steps / 6.0,
                scrub=float(np.nanmean([side[:, j][ground[:, j]].mean() if ground[:, j].any() else np.nan
                                        for j in range(4)])),
                roll=float(np.degrees(np.abs(z["roll"][w])).max()), fell=float(bool(mt.get("fell"))),
                sc=float(bool(mt.get("self_collision"))))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with cf.ThreadPoolExecutor(12) as ex:
        res = [f.result() for f in [ex.submit(run, lab, p, c, s) for lab, p in POL.items() for c in CASES for s in (0, 1)]]
    rows = {}
    for lab, case, out in res:
        try:
            rows.setdefault((lab, case[0]), []).append(stats(out, case[1]))
        except Exception as e:                                       # noqa: BLE001
            print("failed", out, e)
    print("label        case          | yaw % | disp fin max m | |v_xy| | lift % FL FR RL RR | steps/s/wheel FL FR RL RR "
          "| scrub | roll | fall sc")
    for lab in POL:
        for name, _, _ in CASES:
            r = rows.get((lab, name), [])
            if not r:
                continue
            g = lambda k: np.nanmean([x[k] for x in r], axis=0)  # noqa: E731
            print(f"{lab:12s} {name:13s} | {100 * g('yaw'):5.0f} | {g('dfin'):5.2f} {g('dmax'):5.2f}    | {g('vxy'):.3f}  | "
                  f"{' '.join(f'{100 * v:3.0f}' for v in g('lift'))}  | {' '.join(f'{v:4.2f}' for v in g('sps'))}     "
                  f"| {g('scrub'):.3f} | {g('roll'):4.1f} | {sum(x['fell'] for x in r):.0f} {sum(x['sc'] for x in r):.0f}")
