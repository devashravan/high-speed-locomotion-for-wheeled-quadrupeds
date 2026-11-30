"""Laptop (30 Nov, the team lead's video at wheel friction 0.4: "at start it just spreads its feet out; this is a fail acc to
xTerra"). Does a policy splay its legs on a slippery floor? Local evaluator copy, measured leg curve, flipped braking,
sensor noise on. Scenarios, each at the wheel sliding friction values in MU_LIST:
  stand   command 0 0 0 for 6 s            walk1  command 1 0 0 for 6 s        dash  top command, 8 s
  turn    command 0 0 1 (turn on the spot) for 6 s
Per run: left-right wheel spacing (track) front / rear in mm from the joint angles (start, widest, end), hip abduction
(deg, + = outward, widest), how far the wheels slid sideways, trunk height lowest, fall / self-contact.
Usage: python mu_start.py <label>=<jit> [...]     env MU_LIST="0.8 0.4", MU_JOBS=2, MU_SCEN="stand walk1 dash"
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
DEPLOY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\m3_2380\deploy.yaml"
POL = dict(a.split("=", 1) for a in sys.argv[1:])
MUS = os.environ.get("MU_LIST", "0.8 0.4").split()
SCEN = os.environ.get("MU_SCEN", "stand walk1 dash").split()
CMD = {"stand": (["0", "0", "0"], "6"), "walk1": (["1", "0", "0"], "6"), "dash": (["max", "0", "0"], "8"), "turn": (["0", "0", "1"], "6")}

m = mujoco.MjModel.from_xml_path(os.path.join(EV, "xterra_loco", "mjlab", "assets", "dhav1w", "xmls", "dhav1w.xml"))
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
HIP_SIGN = np.array([1.0, -1.0, 1.0, -1.0])


def wheels(q):
    d.qpos[:] = m.qpos0
    d.qpos[ADR] = q
    mujoco.mj_kinematics(m, d)
    R, p = d.xmat[1].reshape(3, 3), d.xpos[1]
    return np.array([R.T @ (d.xpos[b] - p) for b in WB])


def run(job):
    lab, pol, sc, mu = job
    out = os.path.join(EV, "out", f"mu_{lab}_{sc}_{mu}")
    c, dur = CMD[sc]
    a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", DEPLOY, "--name", sc, "--leg-curve", "measured",
         "--obs-noise", "1", "--noise-seed", "0", "--seed", "0", "--no-plot", "--out", out, "--cmd-vel", *c, "--duration", dur, "--friction", mu]
    if sc == "dash":
        a += ["--heading-hold", "line"]
    env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
    r = subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        return lab, sc, mu, None, (r.stdout[-200:] + r.stderr[-200:])
    z = np.load(f[0])
    me = json.load(open(os.path.join(os.path.dirname(f[0]), "metrics.json")))["metrics"]
    q = z["jpos"]
    W = np.array([wheels(x) for x in q[::2]])
    trf, trr = 1000 * (W[:, 0, 1] - W[:, 1, 1]), 1000 * (W[:, 2, 1] - W[:, 3, 1])
    hip = np.degrees(q[::2][:, [0, 4, 8, 12]] * HIP_SIGN)
    t = z["t"][::2]
    k1 = t <= t[0] + 2.0
    return lab, sc, mu, dict(trf0=trf[0], trfmax=trf.max(), trf2=trf[k1].max(), trfend=np.median(trf[-25:]), trr0=trr[0], trrmax=trr.max(), trr2=trr[k1].max(),
                             trrend=np.median(trr[-25:]), hipmax=hip.max(), hip2=hip[k1].max(axis=0), hipend=np.median(hip[-25:], axis=0),
                             zmin=float(z["pz"].min()), zend=float(np.median(z["pz"][-25:])), vx=float(np.median(z["vx"][-50:])), vpk=float(z["vx"].max()),
                             fell=me.get("fell"), selfc=me.get("self_collision"), sc_steps=int((z["self_contacts"] > 0).sum()),
                             ydrift=float(z["py"][-1] - z["py"][0]), yaw=float(np.degrees(z["yaw"][-1] - z["yaw"][0]))), ""


jobs = [(lab, pol, sc, mu) for lab, pol in POL.items() for sc in SCEN for mu in MUS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("MU_JOBS", "2"))) as ex:
    res = list(ex.map(run, jobs))
print("model    scenario  mu  | track front: start  widest(first 2 s)  widest  end | track rear: start  widest(2 s)  widest  end | hip out max deg (first 2 s, FL FR RL RR) | "
      "trunk height lowest / end | speed end / max | fell  self-contact (steps) | side drift m, yaw deg")
for lab, sc, mu, r, err in res:
    if r is None:
        print(f"{lab:8s} {sc:8s} {mu:4s} | no result {err[:160]}")
        continue
    print(f"{lab:8s} {sc:8s} {mu:4s} | {r['trf0']:17.0f} {r['trf2']:14.0f} {r['trfmax']:10.0f} {r['trfend']:5.0f} | {r['trr0']:16.0f} {r['trr2']:10.0f} {r['trrmax']:9.0f} {r['trrend']:5.0f} | "
          f"{r['hip2'][0]:5.1f} {r['hip2'][1]:5.1f} {r['hip2'][2]:5.1f} {r['hip2'][3]:5.1f} | {r['zmin']:.3f} / {r['zend']:.3f} | {r['vx']:5.2f} / {r['vpk']:5.2f} | "
          f"{str(r['fell']):5s} {str(r['selfc']):5s} ({r['sc_steps']}) | {r['ydrift']:+.2f}, {r['yaw']:+.0f}")
print("MU_START_DONE")
