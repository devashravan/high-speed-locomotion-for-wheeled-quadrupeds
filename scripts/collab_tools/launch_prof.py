"""Laptop (30 Nov evening, the team lead: "reduce 100 m dash time, increase acceleration"): where the 100 m time goes.
Flat 100 m dash from standing at the top command on the local evaluator copy (measured leg curve, flipped braking,
sensor noise on). Per policy (mean over the noise seeds):
  time from the command to 1 / 2 / 3 / 4 / 5 / 6 m/s, time at 5 / 10 / 25 / 50 / 100 m, mean acceleration 0-3 m/s and
  3-5.5 m/s, largest acceleration (0.2 s window), largest nose-down pitch before 25 m (dip) and when, share of the
  first 3 m/s in which the wheel motors are at >= 90 % of what they can give, largest wheel slip (rim speed minus
  trunk speed) in the launch, widest track in the launch, falls / self-contacts.
Usage: python launch_prof.py <label>=<jit> [...]      env LP_SEEDS="0 1", LP_JOBS=2, LP_MU=0.8, LP_DELAY=0, LP_CMD=max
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
SEEDS = os.environ.get("LP_SEEDS", "0 1").split()
MU = os.environ.get("LP_MU", "")
LAT = os.environ.get("LP_DELAY", "0")
CMD = os.environ.get("LP_CMD", "max")
R = 0.086

m = mujoco.MjModel.from_xml_path(os.path.join(EV, "xterra_loco", "mjlab", "assets", "dhav1w", "xmls", "dhav1w.xml"))
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]


def track(q):
    d.qpos[:] = m.qpos0
    d.qpos[ADR] = q
    mujoco.mj_kinematics(m, d)
    Rm, p = d.xmat[1].reshape(3, 3), d.xpos[1]
    w = np.array([Rm.T @ (d.xpos[b] - p) for b in WB])
    return 1000 * (w[0, 1] - w[1, 1]), 1000 * (w[2, 1] - w[3, 1])


def run(job):
    lab, pol, seed = job
    out = os.path.join(EV, "out", f"lp_{lab}_s{seed}_l{LAT}_mu{MU or 'd'}_c{CMD}")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", DEPLOY, "--name", "dash", "--leg-curve", "measured",
             "--obs-noise", "1", "--noise-seed", seed, "--seed", "0", "--no-plot", "--out", out, "--cmd-vel", CMD, "0", "0", "--distance", "100",
             "--heading-hold", "line", "--latency-ms", LAT]
        if MU:
            a += ["--friction", MU]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
        subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        return lab, None
    z = np.load(f[0])
    me = json.load(open(os.path.join(os.path.dirname(f[0]), "metrics.json")))["metrics"]
    t, vx, pr, cmd = z["t"], z["vx"], z["progress"], z["cmd_vx"]
    k0 = int(np.argmax(cmd > 0.1))
    t = t - t[k0]
    dt = float(np.median(np.diff(t)))

    def t_at(arr, val):
        k = int(np.argmax(arr[k0:] >= val)) + k0
        if arr[k] < val:
            return np.nan
        return float(t[k - 1] + (val - arr[k - 1]) / max(arr[k] - arr[k - 1], 1e-9) * (t[k] - t[k - 1])) if k > k0 else 0.0

    n = int(round(0.2 / dt))
    vs = np.convolve(vx, np.ones(n) / n, mode="same")
    acc = np.gradient(vs, dt)
    k25 = int(np.argmax(pr >= 25.0)) or len(t) - 1
    pitch = np.degrees(z["pitch"])
    kd = k0 + int(np.argmax(pitch[k0:k25]))
    wq = z["jvel"][:, 3::4]
    tw = np.abs(z["tau"][:, 3::4])
    avail = np.clip(14.0 * (1.0 - np.abs(wq) / 45.0), 0.05, 14.0)
    k3 = int(np.argmax(vx[k0:] >= 3.0)) + k0
    slip = (wq.mean(axis=1) * R - vx)
    tr = np.array([track(q) for q in z["jpos"][k0:k25:3]])
    v_t = [t_at(vx, v) for v in (1, 2, 3, 4, 5, 6)]
    d_t = [t_at(pr - pr[k0], x) for x in (5, 10, 25, 50, 100)]
    return lab, dict(v_t=v_t, d_t=d_t, a03=3.0 / v_t[2] if v_t[2] == v_t[2] else np.nan,
                     a35=2.5 / (t_at(vx, 5.5) - v_t[2]) if v_t[2] == v_t[2] else np.nan, amax=float(acc[k0:k25].max()), dip=float(pitch[kd]), tdip=float(t[kd]),
                     vdip=float(vx[kd]), wsat=100 * float((tw[k0:k3] >= 0.9 * avail[k0:k3]).mean()), slip=float(slip[k0:k3].max()),
                     trf=float(tr[:, 0].max()), trr=float(tr[:, 1].max()), peak=me.get("vx_peak"), time=me.get("dash_time_s"), fell=bool(me.get("fell")),
                     selfc=bool(me.get("self_collision")), pmin=float(pitch[k0:k25].min()), zmin=float(z["pz"][k0:k25].min()),
                     settle=float(-z["t"][0] + z["t"][k0]))


jobs = [(lab, pol, s) for lab, pol in POL.items() for s in SEEDS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("LP_JOBS", "2"))) as ex:
    res = list(ex.map(run, jobs))
print(f"flat 100 m dash from standing, command {CMD}, wheel friction {MU or '0.8 (default)'}, delay {LAT} ms, seeds {' '.join(SEEDS)}; times in s from the command")
print(f"{'model':9s} | to 1    2    3    4    5    6 m/s  | at 5 m  10 m  25 m  50 m  100 m | accel 0-3  3-5.5  max m/s2 | dip deg (at s, m/s) nose-up min | wheel motors >=90 % | slip max m/s | "
      f"track max F / R | lowest trunk | peak  | fell self")
for lab in POL:
    rs = [r for l, r in res if l == lab and r is not None]
    if not rs:
        print(f"{lab:9s} | no result")
        continue
    g = lambda k: np.nanmean([r[k] for r in rs], axis=0)        # noqa: E731
    v, x = g("v_t"), g("d_t")
    print(f"{lab:9s} | {v[0]:4.2f} {v[1]:4.2f} {v[2]:4.2f} {v[3]:4.2f} {v[4]:4.2f} {v[5]:5.2f}   | {x[0]:6.2f} {x[1]:5.2f} {x[2]:5.2f} {x[3]:5.2f} {x[4]:6.2f} | "
          f"{g('a03'):9.2f} {g('a35'):6.2f} {g('amax'):5.2f}      | {g('dip'):4.1f} ({g('tdip'):.1f}, {g('vdip'):.1f}) {g('pmin'):12.1f}    | {g('wsat'):15.0f} %   | {g('slip'):8.2f}     | "
          f"{g('trf'):5.0f} / {g('trr'):.0f}   | {g('zmin'):9.3f}    | {g('peak'):.3f} | {sum(r['fell'] for r in rs)} {sum(r['selfc'] for r in rs)}")
print("LAUNCH_PROF_DONE")
