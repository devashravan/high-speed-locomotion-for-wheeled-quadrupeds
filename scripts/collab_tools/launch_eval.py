"""Launch comparison (25 Nov, P2-P4): 100 m dash from standing at max command (declared cap from the package's
deploy.yaml), measured law, obs-noise 1, noise seeds 0-5. Per label (mean, worst): peak nose-down pitch in the first
2.5 s, nose-up minimum after it (overshoot), min base height 0-2 s, time to 3 / 4 / 5 m/s, 100 m time, mean front
wheel x relative to its thigh pivot over 0-2 s (planar FK of the logged angles), falls, self-contacts.
Usage (Mars): launch_eval.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
SEEDS = range(6)


def run(lab, pol, s):
    out = os.path.join(OUT, f"{lab}_s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "launch", "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--heading-hold", "line",
               "--cmd-vel", "max", "0", "0", "--distance", "100", "--out", out]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, out


def stats(out):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t, vx, cv, jp = z["t"], z["vx"], z["cmd_vx"], z["jpos"]
    t0 = t[np.nonzero(cv > 0.1)[0][0]]
    p = np.degrees(z["pitch"])
    w = (t >= t0) & (t < t0 + 2.5)
    k = int(np.argmax(np.where(w, p, -1e9)))
    after = (t > t[k]) & (t < t0 + 4.0)

    def t_at(v):
        i = np.nonzero((t >= t0) & (vx >= v))[0]
        return float(t[i[0]] - t0) if i.size else np.nan
    l = (t >= t0) & (t < t0 + 2.0)
    t1, t2 = jp[l][:, [1, 5]], jp[l][:, [2, 6]]
    xf = -0.25 * np.sin(t1) - 0.2209 * np.sin(t1 + t2)
    return dict(dip=float(p[k]), up=float(p[after].min()) if after.any() else np.nan,
                hmin=float(z["height"][l].min()), t3=t_at(3), t4=t_at(4), t5=t_at(5),
                dash=float(mt.get("dash_time_s") or np.nan), xf=1000 * float(xf.mean()),
                fell=float(bool(mt.get("fell"))), sc=float(bool(mt.get("self_collision"))))


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(6) as ex:
    res = [f.result() for f in [ex.submit(run, lab, p, s) for lab, p in POL.items() for s in SEEDS]]
rows = {}
for lab, out in res:
    try:
        rows.setdefault(lab, []).append(stats(out))
    except Exception as e:                                       # noqa: BLE001
        print("failed", out, e)
print("label     | dip mean / worst (deg) | nose-up min | hmin  | t3    t4    t5   | 100 m  | front x 0-2 s (mm) | falls sc")
for lab in POL:
    r = rows.get(lab, [])
    if not r:
        continue
    g = lambda k: np.array([x[k] for x in r])  # noqa: E731
    print(f"{lab:9s} | {g('dip').mean():5.1f} / {g('dip').max():5.1f}          | {np.nanmean(g('up')):6.1f}      | "
          f"{g('hmin').mean():.3f} | {np.nanmean(g('t3')):.2f} {np.nanmean(g('t4')):.2f} {np.nanmean(g('t5')):.2f} | "
          f"{np.nanmean(g('dash')):6.2f} | {g('xf').mean():8.0f}           | {g('fell').sum():3.0f} {g('sc').sum():2.0f}")
