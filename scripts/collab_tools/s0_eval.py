"""S0-40 wheel-governor sweep (26 Nov, ChatGPT Round 92). 100 m dash from standing at max command (the package
deploy.yaml cap), measured law, obs-noise 1, noise seeds 0-5, heading hold line. Per label, mean of 6:
held / peak vx, 100 m time, nose dip (first 2.5 s), wheel joint speed p95 / max and share of wheel-ticks above
40 / 42 / 45 rad/s (whole run, all 4 wheels), wheel mechanical power + / - (sum tau*w over wheels, mean W), leg
saturation share, time to 3 / 5 m/s, falls, self-contacts. Usage (Mars): s0_eval.py <out_dir> <label>=<jit> [...]"""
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
W = [3, 7, 11, 15]


def run(lab, pol, s):
    out = os.path.join(OUT, f"{lab}_s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "s0", "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--heading-hold", "line",
               "--cmd-vel", "max", "0", "0", "--distance", "100", "--out", out]
        if "%" in lab:                       # TQ0 (ChatGPT Round 101): label "name%0.95" = motor torque limits x 0.95
            cmd += ["--torque-scale", lab.split("%", 1)[1]]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, out


def stats(out):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t, vx, cv = z["t"], z["vx"], z["cmd_vx"]
    t0 = t[np.nonzero(cv > 0.1)[0][0]]
    p = np.degrees(z["pitch"])
    w25 = (t >= t0) & (t < t0 + 2.5)
    wv = np.abs(z["jvel"][:, W])
    pw = (z["tau"][:, W] * z["jvel"][:, W]).sum(1)

    def t_at(v):
        i = np.nonzero((t >= t0) & (vx >= v))[0]
        return float(t[i[0]] - t0) if i.size else np.nan
    return dict(held=float(mt.get("vx_held") or np.nan), peak=float(mt.get("vx_peak") or np.nan),
                dash=float(mt.get("dash_time_s") or np.nan), dip=float(p[w25].max()),
                p95=float(np.percentile(wv, 95)), wmax=float(wv.max()), o40=float((wv > 40).mean()),
                o42=float((wv > 42).mean()), o45=float((wv > 45).mean()), ppos=float(np.clip(pw, 0, None).mean()),
                pneg=float(np.clip(pw, None, 0).mean()), lsat=float(np.mean(z["leg_sat"])), t3=t_at(3), t5=t_at(5),
                fell=float(bool(mt.get("fell"))), sc=float(bool(mt.get("self_collision"))))


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(12) as ex:
    res = [f.result() for f in [ex.submit(run, lab, p, s) for lab, p in POL.items() for s in SEEDS]]
rows = {}
for lab, out in res:
    try:
        rows.setdefault(lab, []).append(stats(out))
    except Exception as e:                                       # noqa: BLE001
        print("failed", out, e)
print("label      | held  peak  | 100 m  | dip  | wheel p95 max | >40 >42 >45 %  | P+ W  P- W | legsat | t3   t5   | fall sc")
for lab in POL:
    r = rows.get(lab, [])
    if not r:
        continue
    g = lambda k: float(np.nanmean([x[k] for x in r]))  # noqa: E731
    print(f"{lab:10s} | {g('held'):5.2f} {g('peak'):5.2f} | {g('dash'):6.2f} | {g('dip'):4.1f} | {g('p95'):5.1f} "
          f"{max(x['wmax'] for x in r):5.1f} | {100 * g('o40'):4.1f} {100 * g('o42'):4.1f} {100 * g('o45'):4.1f} | "
          f"{g('ppos'):5.0f} {g('pneg'):5.0f} | {g('lsat'):.3f}  | {g('t3'):.2f} {g('t5'):.2f} | "
          f"{sum(x['fell'] for x in r):.0f} {sum(x['sc'] for x in r):.0f}")
