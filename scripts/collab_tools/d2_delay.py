"""Objective D step 1b (27 Nov): does the parent's (a1e_919) better mid-speed tracking survive an action delay?
1076 was made from 919 for delay robustness and lost tracking at commands 4-5; 919 self-collides at 30 ms at the full
command. This asks the same at commands 2 ... 5.5 and in turns. Judge-style evaluator, measured law, obs noise 1,
--seed 0, noise seeds 0-2. Cases per policy and delay 10 / 20 / 30 ms:
  T  (c, 0, 0) from standing, c 2 / 3 / 4 / 4.5 / 5 / 5.5, line hold, 12 s
  Y  (1, 0, 0.5), (4, 0, 0.5), (0, 0, 1), (0.5, 0, 0.5), heading hold off, 10 s
Per case: last-4-s mean of the tracked quantity, bias (T) or share of the command (Y), verdicts per seed
(ok / fell / self / body), minimum same-side wheel-centre distance (FK, after the first second).
Usage (Mars ~/claude_stab): d2_delay.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
import yaw_gate as yg  # noqa: E402
sys.argv = _argv

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
LAGS = (10, 20, 30)
CASES = [(f"T__c{c:g}", (c, 0.0, 0.0)) for c in (2.0, 3.0, 4.0, 4.5, 5.0, 5.5)] + \
        [("Y__vx1_wz0.5", (1.0, 0.0, 0.5)), ("Y__vx4_wz0.5", (4.0, 0.0, 0.5)), ("Y__vx0_wz1", (0.0, 0.0, 1.0)),
         ("Y__vx0.5_wz0.5", (0.5, 0.0, 0.5))]


def run(lab, pol, name, cmd, lag, s):
    out = os.path.join(OUT, lab, f"{name}_lat{lag}__s{s}")
    if not (os.path.exists(os.path.join(out, "metrics.json")) and os.path.exists(os.path.join(out, "timeseries.npz"))):
        a = [yg.PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "d2", "--out", out, "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--latency-ms", str(lag),
             "--cmd-vel"] + [f"{c:g}" for c in cmd]
        a += ["--heading-hold", "line", "--duration", "12"] if name[0] == "T" else ["--heading-hold", "off", "--duration", "10"]
        env = {**os.environ, "PYTHONPATH": yg.RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "PYTHONUTF8": "1"}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(a, cwd=yg.RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, name, cmd, lag, s, out


def read(out, cmd):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    w = t >= t[-1] - 4.0
    key, ref = ("wz", cmd[2]) if cmd[2] else ("vx", cmd[0])
    gap = np.inf
    for row in z["jpos"][t >= t[0] + 1.0][::2]:
        yg.d.qpos[:] = yg.m.qpos0
        yg.d.qpos[yg.ADR] = row
        mujoco.mj_kinematics(yg.m, yg.d)
        x = [yg.d.xpos[b] for b in yg.WB]
        gap = min(gap, np.linalg.norm(x[0] - x[2]), np.linalg.norm(x[1] - x[3]))
    v = "fell" if mt.get("fell") else "self" if mt.get("self_collision") else "body" if mt.get("body_contact") else "ok"
    return dict(got=float(z[key][w].mean()), ref=ref, vx=float(z["vx"][w].mean()), v=v, gap=1000 * float(gap),
                roll=float(np.degrees(np.abs(z["roll"])).max()))


os.makedirs(OUT, exist_ok=True)
jobs = [(lab, pol, n, c, lag, s) for n, c in CASES for lag in LAGS for s in (0, 1, 2) for lab, pol in POL.items()]
with cf.ThreadPoolExecutor(int(os.environ.get("XT_JOBS", "16"))) as ex:
    done = [f.result() for f in [ex.submit(run, *j) for j in jobs]]
res = {}
for lab, name, cmd, lag, s, out in done:
    try:
        res.setdefault((name, lag, lab), []).append(read(out, cmd))
    except Exception as e:                                           # noqa: BLE001
        print("FAILED", lab, name, lag, s, type(e).__name__, str(e)[:80])
print(f"runs {len(done)}; T rows: bias of the last-4-s mean vx to the command; Y rows: share of the commanded yaw rate (and vx got)")
print("case             delay | " + " | ".join(f"{lab:>10s}: got    bias/share  verdicts (3 seeds)   gap min mm  roll max" for lab in POL))
for name, cmd in CASES:
    for lag in LAGS:
        cells = []
        for lab in POL:
            rs = res.get((name, lag, lab), [])
            if not rs:
                cells.append(" " * 70)
                continue
            got = float(np.mean([x["got"] for x in rs]))
            q = f"{got - rs[0]['ref']:+6.2f}    " if name[0] == "T" else f"{100 * got / rs[0]['ref']:4.0f} % vx {np.mean([x['vx'] for x in rs]):4.2f}"
            cells.append(f"{'':10s}  {got:5.2f}  {q:14s} {' '.join(x['v'] for x in rs):18s}   {min(x['gap'] for x in rs):6.1f}     {max(x['roll'] for x in rs):5.1f}")
        print(f"{name:16s} {lag:3d}   | " + " | ".join(cells))
    print()
print("D2_DONE")
