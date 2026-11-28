"""Hard-stop test (28 Nov): how safely does a policy stop from a sprint? Judge-style evaluator, measured law, obs noise 1,
--seed 0, noise seeds 0-11. Schedule: sprint command for 6 s from standing, then a step to the stop command for 4 s:
  rev   7.0 -> -0.76      zero  7.0 -> 0      slow  7.0 -> 1.0      rev6  6.1 -> -0.76 (the battery's own step)
Per policy and case over the 12 seeds: falls / self-contact / body-contact, peak nose-down pitch after the step (mean,
worst, seeds above 20 deg), peak deceleration over 0.2 s (m/s2), time until |vx - command| < 0.3 m/s, and the minimum
same-side wheel-centre distance during the stop (FK).
Usage (Mars ~/claude_stab): d15_stop.py <out_dir> <label>=<jit> [...]"""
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
CASES = {"rev": (7.0, -0.76), "zero": (7.0, 0.0), "slow": (7.0, 1.0), "rev6": (6.1, -0.76)}
T_STEP, T_END = 6.0, 10.0


def run(lab, pol, name, s):
    v0, v1 = CASES[name]
    out = os.path.join(OUT, lab, f"{name}__s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        a = [yg.PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "stop", "--out", out, "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--obs-noise", "1", "--noise-seed", str(s), "--heading-hold", "heading",
             "--cmd-schedule", f"0:{v0:g},0,0", f"{T_STEP:g}:{v1:g},0,0", "--duration", f"{T_END:g}"]
        env = {**os.environ, "PYTHONPATH": yg.RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "PYTHONUTF8": "1"}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".log", "w") as lg:
            subprocess.run(a, cwd=yg.RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, name, s, out


def read(out, v1):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t, vx = z["t"], z["vx"]
    cx = z["cmd_vx"]
    ch = np.nonzero(np.abs(np.diff(cx)) > 1e-6)[0]
    k = int(ch[-1]) + 1 if len(ch) else int(np.argmax(t >= t[0] + 1.0 + T_STEP))
    seg = slice(k, len(t))
    pitch = np.degrees(z["pitch"][seg])
    dec = -(vx[k + 10:] - vx[k:-10]) / 0.2 if len(t) - k > 12 else np.zeros(1)
    hit = np.nonzero(np.abs(vx[seg] - v1) < 0.3)[0]
    gap = np.inf
    for row in z["jpos"][seg][::2]:
        yg.d.qpos[:] = yg.m.qpos0
        yg.d.qpos[yg.ADR] = row
        mujoco.mj_kinematics(yg.m, yg.d)
        x = [yg.d.xpos[b] for b in yg.WB]
        gap = min(gap, np.linalg.norm(x[0] - x[2]), np.linalg.norm(x[1] - x[3]))
    v = "fell" if mt.get("fell") else "self" if mt.get("self_collision") else "body" if mt.get("body_contact") else "ok"
    return dict(v=v, v0=float(vx[max(k - 5, 0):k].mean()), pitch=float(pitch.max()), dec=float(dec.max()),
                tset=float(t[k + hit[0]] - t[k]) if hit.size else float("nan"), gap=1000 * float(gap))


os.makedirs(OUT, exist_ok=True)
jobs = [(lab, pol, n, s) for n in CASES for s in range(12) for lab, pol in POL.items()]
with cf.ThreadPoolExecutor(int(os.environ.get("XT_JOBS", "16"))) as ex:
    done = [f.result() for f in [ex.submit(run, *j) for j in jobs]]
res, bad = {}, 0
for lab, name, s, out in done:
    try:
        res.setdefault((name, lab), []).append(read(out, CASES[name][1]))
    except Exception as e:                                           # noqa: BLE001
        bad += 1
        print("FAILED", lab, name, s, type(e).__name__, str(e)[:100])
print(f"runs {len(done)}, unreadable {bad}")
print("case (command step)        label        | speed at step | fell / self / body of n | peak nose-down pitch deg: mean  worst  seeds > 20 | "
      "peak decel m/s2 mean | settle s | wheel gap min mm")
for name, (v0, v1) in CASES.items():
    for lab in POL:
        rs = res.get((name, lab), [])
        if not rs:
            continue
        c = {k: sum(x["v"] == k for x in rs) for k in ("fell", "self", "body")}
        p = [x["pitch"] for x in rs]
        print(f"{name:5s} ({v0:g} -> {v1:g})".ljust(26) + f" {lab:12s} | {np.mean([x['v0'] for x in rs]):5.2f}         | "
              f"{c['fell']} / {c['self']} / {c['body']} of {len(rs)}".ljust(26) + f"| {np.mean(p):30.1f}  {np.max(p):5.1f}  {sum(v > 20 for v in p):6d}       | "
              f"{np.mean([x['dec'] for x in rs]):6.1f}               | {np.nanmean([x['tset'] for x in rs]):5.2f}    | {min(x['gap'] for x in rs):6.1f}")
    print()
print("STOP_DONE")
