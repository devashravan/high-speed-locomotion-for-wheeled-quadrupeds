"""Robust3 speed checks (26 Nov, for ChatGPT Round 90). 100 m dash at max command (package cap), measured law,
obs-noise 1, noise seeds 0-5. Variants pass extra evaluator args (e.g. --handover-policy W3B: W3B drives the launch,
Robust3 cruises). Prints held / peak speed, 100 m time, launch dip, falls, self-contacts, and the airborne share and
peak wheel load are left to the gait tools.
Usage (Mars): r3_check.py <out_dir> "<label>|<jit>|<extra args>" [...]"""
import concurrent.futures as cf
import json
import os
import shlex
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
SPECS = [a.split("|") for a in sys.argv[2:]]


def run(lab, pol, extra, s):
    out = os.path.join(OUT, f"{lab}_s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "r3", "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--heading-hold", "line",
               "--cmd-vel", "max", "0", "0", "--distance", "100", "--out", out] + shlex.split(extra)
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, out


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(6) as ex:
    res = [f.result() for f in [ex.submit(run, lab, pol, extra, s) for lab, pol, extra in SPECS for s in range(6)]]
rows = {}
for lab, out in res:
    try:
        m = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
        z = np.load(os.path.join(out, "timeseries.npz"))
        t, cv = z["t"], z["cmd_vx"]
        t0 = t[np.nonzero(cv > 0.1)[0][0]]
        p = np.degrees(z["pitch"][(t >= t0) & (t < t0 + 2.5)])
        rows.setdefault(lab, []).append((m.get("vx_held") or np.nan, m.get("vx_peak") or np.nan,
                                          m.get("dash_time_s") or np.nan, float(p.max()), float(bool(m.get("fell"))),
                                          float(bool(m.get("self_collision")))))
    except Exception as e:                                       # noqa: BLE001
        print("failed", out, e)
print("label            held   peak   100 m   dip(deg)  falls sc   (6 noisy dashes, measured law)")
for lab, _, _ in SPECS:
    a = np.array(rows.get(lab, []), dtype=float)
    if a.size:
        print(f"{lab:16s} {np.nanmean(a[:, 0]):5.2f}  {np.nanmax(a[:, 1]):5.2f}  {np.nanmean(a[:, 2]):6.2f}  "
              f"{np.nanmean(a[:, 3]):6.1f}    {a[:, 4].sum():3.0f} {a[:, 5].sum():2.0f}")
