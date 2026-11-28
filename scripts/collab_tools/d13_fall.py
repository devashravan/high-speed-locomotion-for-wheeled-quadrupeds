"""Replay of the battery case that d2f @1399 fails: B/random_cmds scenario seed 2 (--cmd-random 3 5 --duration 30),
measured law, obs noise 1, noise seeds 0-2. Per policy and noise seed: verdict, the command segments (start time and
(vx, vy, wz)) with the achieved means, and for a fall the 3 s before it sampled every 0.2 s: command, speed, pitch,
roll, height, front / rear thigh and calf angles (deg, mean of left and right).
Usage (Mars ~/claude_stab): d13_fall.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
SCEN = int(os.environ.get("XT_D13_SEED", "2"))


def run(lab, pol, ns):
    out = os.path.join(OUT, lab, f"rc{SCEN}__s{ns}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "rc", "--out", out, "--leg-curve", "measured",
             "--no-plot", "--seed", str(SCEN), "--obs-noise", "1", "--noise-seed", str(ns), "--cmd-random", "3", "5",
             "--duration", "30"]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "PYTHONUTF8": "1"}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".log", "w") as lg:
            subprocess.run(a, cwd=RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, ns, out


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(9) as ex:
    done = [f.result() for f in [ex.submit(run, lab, pol, ns) for lab, pol in POL.items() for ns in (0, 1, 2)]]
first = True
for lab, ns, out in done:
    try:
        mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception as e:                                           # noqa: BLE001
        print("FAILED", lab, ns, type(e).__name__, str(e)[:100])
        continue
    if first:
        print("npz keys:", " ".join(sorted(z.files)))
        first = False
    t = z["t"]
    g = lambda k: z[k] if k in z.files else np.zeros_like(t)  # noqa: E731
    cx, cy, cw = g("cmd_vx"), g("cmd_vy"), g("cmd_wz")
    v = "FELL" if mt.get("fell") else "self" if mt.get("self_collision") else "body" if mt.get("body_contact") else "ok"
    print(f"\n==== {lab}  noise seed {ns}: {v}, ended at t = {t[-1]:.2f} s, distance {float(np.hypot(z['px'][-1] - z['px'][0], z['py'][-1] - z['py'][0])):.1f} m")
    ch = np.nonzero((np.abs(np.diff(cx)) > 1e-6) | (np.abs(np.diff(cy)) > 1e-6) | (np.abs(np.diff(cw)) > 1e-6))[0] + 1
    seg = [0] + list(ch) + [len(t)]
    print("  segment start s | command vx vy wz      | achieved vx vy wz (mean)  | max |pitch| |roll| deg | min height")
    for a, b in zip(seg[:-1], seg[1:]):
        if b - a < 2:
            continue
        s = slice(a, b)
        print(f"  {t[a]:7.2f}         | {cx[a]:+5.2f} {cy[a]:+5.2f} {cw[a]:+5.2f}    | {z['vx'][s].mean():+5.2f} {z['vy'][s].mean():+5.2f} {z['wz'][s].mean():+5.2f}"
              f"        | {np.degrees(np.abs(z['pitch'][s])).max():5.1f} {np.degrees(np.abs(z['roll'][s])).max():5.1f}        | {z['pz'][s].min():.3f}")
    if ns in (0, 2) or v == "FELL":
        k = int(ch[-1]) if len(ch) else len(t) - 100            # the last command change (sprint -> reverse here)
        print(f"  around the last command change at t = {t[k]:.2f} s (every 0.1 s); decel = -d(vx)/dt over the 0.1 s:")
        print("     t     | cmd vx   wz  |   vx    wz | pitch  roll | height | thigh F / R deg | calf F / R deg | wheel speed F / R rad/s | wheel action F / R | decel m/s2")
        q, qd = z["jpos"], z["jvel"]
        act = z["actions"]
        for i in range(max(k - 10, 0), min(k + 70, len(t)), 5):
            dec = -(z["vx"][min(i + 5, len(t) - 1)] - z["vx"][i]) / max(t[min(i + 5, len(t) - 1)] - t[i], 1e-6)
            th, ca = np.degrees(q[i, [1, 5, 9, 13]]), np.degrees(q[i, [2, 6, 10, 14]])
            wv = qd[i, [3, 7, 11, 15]]
            print(f"   {t[i]:6.2f}  | {cx[i]:+5.2f} {cw[i]:+5.2f} | {z['vx'][i]:+5.2f} {z['wz'][i]:+5.2f} | {np.degrees(z['pitch'][i]):+5.1f} {np.degrees(z['roll'][i]):+5.1f} | "
                  f"{z['pz'][i]:.3f}  | {th[:2].mean():+6.1f} / {th[2:].mean():+6.1f} | {ca[:2].mean():+6.1f} / {ca[2:].mean():+6.1f} | {wv[:2].mean():+6.1f} / {wv[2:].mean():+6.1f}"
                  f"           | {5 * act[i, [3, 7]].mean():+6.1f} / {5 * act[i, [11, 15]].mean():+6.1f}    | {dec:+5.1f}")
print("FALL_DONE")
