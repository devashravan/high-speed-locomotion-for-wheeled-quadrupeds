"""P1 posture sweep (25 Nov). Fixed commands from standing (12 s, judge-style evaluator, measured law, obs-noise 1,
noise seeds 0-2) for each labelled policy; cruise window = last 4 s. Per label x command (mean over seeds): held speed,
rear / front track (mm), rear / front hip (deg, + outward), rear wheel offset outside its thigh pivot (mm), roll RMS and
roll-rate RMS (deg, deg/s), min same-side wheel gap (mm, whole run), falls, self-contacts, wheel slip.
Usage (Mars): p1_sweep.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import mujoco
import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
CMDS, SEEDS = (3.0, 4.0, 5.0, 5.5, 6.0), (0, 1, 2)
m = mujoco.MjModel.from_xml_path(os.path.join(RITH, "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"))
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")]
       for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
TB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_thigh_link") for l in LEGS]
OUTW = np.array([1.0, -1.0, 1.0, -1.0])


def run(lab, pol, c, s):
    out = os.path.join(OUT, f"{lab}_c{c}_s{s}".replace(".", "p"))
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "p1", "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--heading-hold", "line",
               "--cmd-vel", str(c), "0", "0", "--duration", "12", "--out", out]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, c, s, out


def stats(out):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t, jp = z["t"], z["jpos"]
    w = t >= t[-1] - 4.0
    d = mujoco.MjData(m)
    tr_f, tr_r, off_r, gap = [], [], [], []
    for k, row in enumerate(jp[::2]):
        d.qpos[:] = m.qpos0
        d.qpos[ADR] = row
        mujoco.mj_kinematics(m, d)
        x = d.xpos
        g = min(np.linalg.norm(x[WB[0]] - x[WB[2]]), np.linalg.norm(x[WB[1]] - x[WB[3]]))
        gap.append(g)
        if w[::2][k]:
            tr_f.append(abs(x[WB[0]][1] - x[WB[1]][1]))
            tr_r.append(abs(x[WB[2]][1] - x[WB[3]][1]))
            off_r.append(np.mean([OUTW[i] * (x[WB[i]][1] - x[TB[i]][1]) for i in (2, 3)]))
    hip = np.degrees(jp[w][:, [0, 4, 8, 12]]) * OUTW
    roll = np.degrees(z["roll"][w])
    return dict(v=float(z["vx"][w].mean()), trr=1000 * np.mean(tr_r), trf=1000 * np.mean(tr_f), hipr=hip[:, 2:].mean(),
                hipf=hip[:, :2].mean(), offr=1000 * np.mean(off_r), roll=float(np.sqrt((roll ** 2).mean())),
                rollr=float(np.degrees(np.sqrt(np.mean(np.diff(z["roll"][w]) ** 2)) / np.median(np.diff(t)))),
                gap=1000 * min(gap), fell=float(bool(mt.get("fell"))), sc=float(bool(mt.get("self_collision"))),
                slip=float(mt.get("wheel_slip_mean") or np.nan))


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(8) as ex:
    res = [f.result() for f in [ex.submit(run, lab, p, c, s) for lab, p in POL.items() for c in CMDS for s in SEEDS]]
rows = {}
for lab, c, s, out in res:
    try:
        rows.setdefault((lab, c), []).append(stats(out))
    except Exception as e:                                       # noqa: BLE001
        print("failed", out, e)
K = ("v", "trr", "trf", "hipr", "hipf", "offr", "roll", "rollr", "gap", "fell", "sc", "slip")
print("label      cmd |   v   | rearTr frontTr | hipR  hipF (deg, + out) | rearOff | rollRMS rollRate | minGap | falls sc | slip")
for lab in POL:
    for c in CMDS:
        r = rows.get((lab, c))
        if not r:
            continue
        a = {k: float(np.nanmean([x[k] for x in r])) for k in K}
        print(f"{lab:10s} {c:3.1f} | {a['v']:5.2f} | {a['trr']:6.0f} {a['trf']:7.0f} | {a['hipr']:5.1f} {a['hipf']:5.1f}"
              f"            | {a['offr']:7.0f} | {a['roll']:7.2f} {a['rollr']:8.1f} | {a['gap']:6.0f} | "
              f"{a['fell'] * len(r):4.0f} {a['sc'] * len(r):2.0f} | {a['slip']:.3f}")
