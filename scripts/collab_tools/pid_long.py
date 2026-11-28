"""From-standing fixed-command runs (20 s, 1 s stand, judge-style evaluator, measured law, obs-noise 1, noise seed 0)
for @395 and a wrapped policy: mean forward speed in 2 s windows, so the time course of the correction is visible.
Usage (Mars): pid_long.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
CMDS = (3.0, 4.0, 5.0, 5.5)


def run(lab, pol, c):
    out = os.path.join(OUT, f"{lab}_c{c}".replace(".", "p"))
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "long", "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", "0", "--obs-noise", "1", "--heading-hold", "line",
               "--settle-s", "1", "--cmd-vel", str(c), "0", "0", "--duration", "20", "--out", out]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception:                                       # noqa: BLE001
        return lab, c, None
    t, vx, cv = z["t"], z["vx"], z["cmd_vx"]
    t0 = t[np.nonzero(cv > 0.1)[0][0]]
    wins = [float(vx[(t >= t0 + a) & (t < t0 + a + 2)].mean()) for a in range(0, 18, 2)]
    return lab, c, wins


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(6) as ex:
    res = [f.result() for f in [ex.submit(run, lab, p, c) for lab, p in POL.items() for c in CMDS]]
print("mean forward speed in 2 s windows after the command (s):  0-2   2-4   4-6   6-8  8-10 10-12 12-14 14-16 16-18")
for lab, c, w in sorted(res, key=lambda r: (r[0], r[1])):
    print(f"{lab:10s} cmd {c:3.1f}: " + ("failed" if w is None else " ".join(f"{v:5.2f}" for v in w)))
