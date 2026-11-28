"""Scripted-trot takeover sweep on the LOCAL evaluator copy (26 Nov, step 3 feasibility). W3B @587 launches, the
held-gait trot (hold_c_mid / hold_c) takes over at speed XT_TROT_V with a blend of XT_TROT_BLEND s. Noise-free,
measured law, cap 6.0, 100 m dash. Prints distance, outcome, speed after takeover, contacts per variant.
Usage: trot_sweep.py <label>=<json>:<v_on>:<blend> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

EV = r"D:\inter iit\rith-eval-local"
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
POL = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\w3b_587\model_587_jit.pt"
SL = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\analysis\speed_limit\results"


def run(spec):
    lab, rest = spec.split("=", 1)
    js, v, bl = rest.split(":")
    out = os.path.join(EV, "out", "trot_" + lab)
    env = {**os.environ, "PYTHONPATH": EV, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", "XT_TROT": "1",
           "XT_TROT_JSON": os.path.join(SL, js), "XT_TROT_V": v, "XT_TROT_BLEND": bl}
    r = subprocess.run([PY, "scripts/eval_scenario_dhav1w.py", "--policy", POL, "--cmd-vel", "max", "0", "0",
                        "--distance", "100", "--heading-hold", "line", "--leg-curve", "measured", "--seed", "0",
                        "--no-plot", "--out", out], cwd=EV, env=env, capture_output=True, text=True)
    take = [l for l in r.stdout.splitlines() if l.startswith("[trot]")]
    try:
        m = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
        z = np.load(os.path.join(out, "timeseries.npz"))
        t, vx = z["t"], z["vx"]
        tt = float(take[0].split("at t ")[1].split(" s")[0]) if take else np.nan
        after = t > tt + 1.0
        res = (f"{lab:14s} dist {m.get('distance_m', 0):6.1f} m  fell {bool(m.get('fell'))!s:5s}  "
               f"selfc {bool(m.get('self_collision'))!s:5s}  dash {m.get('dash_time_s') or float('nan'):6.2f}  "
               f"vx after takeover (+1 s) mean {np.mean(vx[after]) if after.any() else float('nan'):5.2f} "
               f"max {np.max(vx[after]) if after.any() else float('nan'):5.2f}  takeover t {tt:.2f}")
    except Exception as e:                                       # noqa: BLE001
        res = f"{lab:14s} failed: {e} {r.stderr[-300:]}"
    return res


with cf.ThreadPoolExecutor(4) as ex:
    for line in ex.map(run, sys.argv[1:]):
        print(line, flush=True)
