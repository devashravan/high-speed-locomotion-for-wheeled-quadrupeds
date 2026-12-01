"""Laptop (1 Dec, team lead: "find some of my own old checkpoint which does better [on forward + sideways] and use it as
teacher"; the teammate model is ruled out for its stance). Combined forward + lateral command on flat ground, local
evaluator copy (measured leg curve, flipped braking, sensor noise on), CS_DUR s from standing, each policy with its OWN
deploy.yaml. Per run, means over the last 60 %: forward and lateral speed, yaw drift, trunk height, |roll|, pitch, the
widest left-right wheel spacing front / rear (395 mm at rest) and the widest outward hip angle; fall / self-contact.
Usage: python combo_scan.py <label>=<folder or .pt> [...]   env CS_CMDS="2,0.5 3,1 5,0.5 5,1", CS_DUR=8, CS_JOBS=3
"""
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys

import mujoco
import numpy as np

EV = r"D:\inter iit\rith-eval-local"
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
CMDS = [tuple(float(v) for v in c.split(",")) for c in os.environ.get("CS_CMDS", "2,0.5 3,1 5,0.5 5,1").split()]
DUR = os.environ.get("CS_DUR", "8")

m = mujoco.MjModel.from_xml_path(os.path.join(EV, "xterra_loco", "mjlab", "assets", "dhav1w", "xmls", "dhav1w.xml"))
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
HIP_SIGN = np.array([1.0, -1.0, 1.0, -1.0])


def tracks(q):
    d.qpos[:] = m.qpos0
    d.qpos[ADR] = q
    mujoco.mj_kinematics(m, d)
    R, p = d.xmat[1].reshape(3, 3), d.xpos[1]
    w = np.array([R.T @ (d.xpos[b] - p) for b in WB])
    return 1000 * (w[0, 1] - w[1, 1]), 1000 * (w[2, 1] - w[3, 1])


def find(path):
    if os.path.isfile(path):
        dd, pol = os.path.dirname(path), path
    else:
        dd = path
        cand = []
        for pat in ("final.pt", "*_jit.pt", "model_jit.pt"):
            cand += sorted(glob.glob(os.path.join(dd, pat)))
        pol = cand[-1] if cand else None
    dep = next((p for p in (os.path.join(dd, "deploy.yaml"), os.path.join(dd, "params", "deploy.yaml")) if os.path.isfile(p)), None)
    return pol, dep


POL = {a.split("=", 1)[0]: find(a.split("=", 1)[1]) for a in sys.argv[1:]}


def run(job):
    lab, c = job
    pol, dep = POL[lab]
    if not pol or not dep:
        return lab, c, dict(err=f"policy {pol} deploy {dep}")
    out = os.path.join(EV, "out", f"cs_{lab}_{c[0]:g}_{c[1]:g}")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", dep, "--name", "cs", "--leg-curve", "measured",
             "--obs-noise", "1", "--noise-seed", "0", "--seed", "0", "--no-plot", "--out", out, "--cmd-vel", f"{c[0]:g}", f"{c[1]:g}", "0", "--duration", DUR]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
        r = subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
        if not f:
            return lab, c, dict(err=(r.stdout + r.stderr)[-120:].replace("\n", " "))
    z = np.load(f[0])
    me = json.load(open(os.path.join(os.path.dirname(f[0]), "metrics.json")))["metrics"]
    t = z["t"]
    k0 = int(np.argmax((np.abs(z["cmd_vx"]) + np.abs(z["cmd_vy"])) > 1e-3))
    tt = t[k0:] - t[k0]
    late = tt >= 0.4 * tt[-1]
    q = z["jpos"][k0:][late]
    tr = np.array([tracks(x) for x in q[::4]])
    hip = (np.degrees(q[:, 0::4]) * HIP_SIGN).max()
    return lab, c, dict(vx=float(z["vx"][k0:][late].mean()), vy=float(z["vy"][k0:][late].mean()), wz=float(z["wz"][k0:][late].mean()),
                        h=float(z["pz"][k0:][late].mean()), roll=float(np.degrees(np.abs(z["roll"][k0:][late])).mean()),
                        pitch=float(np.degrees(z["pitch"][k0:][late]).mean()), trf=float(tr[:, 0].max()), trr=float(tr[:, 1].max()), hip=float(hip),
                        fell=bool(me.get("fell")), selfc=bool(me.get("self_collision")), cmd=(float(z["cmd_vx"].max()), float(z["cmd_vy"].max())))


jobs = [(lab, c) for lab in POL for c in CMDS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("CS_JOBS", "3"))) as ex:
    res = list(ex.map(run, jobs))
print(f"combined forward + lateral command, flat, {DUR} s from standing, sensor noise on; means over the last 60 %")
print("score = mean over the commands of (|vx - cmd| + |vy - cmd|); stance: height m, mean |roll| deg, widest track F / R mm (395 at rest), widest hip out deg")
rows = []
for lab in POL:
    rs = [(c, r) for l, c, r in res if l == lab]
    if any("err" in r for _, r in rs):
        print(f"{lab:16s} | no result: {[r['err'][:60] for _, r in rs if 'err' in r][0]}")
        continue
    sc = np.mean([abs(r["vx"] - c[0]) + abs(r["vy"] - c[1]) for c, r in rs])
    rows.append((sc, lab, rs))
for sc, lab, rs in sorted(rows):
    cells = " | ".join(f"({c[0]:g},{c[1]:g}) -> {r['vx']:4.2f} {r['vy']:+5.2f}" + (" FELL" if r["fell"] else "") + (" SELF" if r["selfc"] else "") for c, r in rs)
    st = f"h {np.mean([r['h'] for _, r in rs]):.3f} roll {np.mean([r['roll'] for _, r in rs]):4.1f} track {max(r['trf'] for _, r in rs):3.0f}/{max(r['trr'] for _, r in rs):3.0f} hip {max(r['hip'] for _, r in rs):4.1f}"
    clip = [c for c, r in rs if abs(r["cmd"][1] - c[1]) > 1e-3]
    print(f"{lab:16s} score {sc:4.2f} | {cells} | {st}" + (f" [lateral cmd clipped in {clip}]" if clip else ""))
print("COMBO_SCAN_DONE")
