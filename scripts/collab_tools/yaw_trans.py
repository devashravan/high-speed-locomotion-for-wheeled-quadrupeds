"""Turn-in-place transitions and robustness (26 Nov, ChatGPT Round 93 gates). Judge-style evaluator, measured law,
obs-noise 1, noise seeds 0-1. Cases (command schedules after the 1 s settle, T:VX,VY,WZ):
  start_stop   0:0,0,1  6:0,0,0                   turn then stop; must settle on the spot
  reverse      0:0,0,1  4:0,0,-1  8:0,0,0          direction reversal
  yaw_to_fwd   0:0,0,1  4:2,0,0   7:4,0,0          stepping turn -> driving
  fwd_to_yaw   0:3,0,0  3:0,0,1   8:0,0,0          driving -> stepping turn
  slow_yaw     0:0,0,0.3                            low yaw rate
  low_mu       (0,0,1) friction 0.25;  mid_mu (0,0,1) friction 0.5;  payload (0,0,1) + 10 kg;  rough (0,0,0.6) random_rough
Per case: falls, self-contacts, max roll / pitch, mean |wz| achieved in each segment, final trunk distance from the
position at the end of the settle (for the pure-turn cases), max wheel lift share. Usage: yaw_trans.py <out> <label>=<jit>..."""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
CASES = {
    "start_stop": (["--cmd-schedule", "0:0,0,1", "6:0,0,0", "--duration", "10"], [(0, 6), (7, 10)]),
    "reverse": (["--cmd-schedule", "0:0,0,1", "4:0,0,-1", "8:0,0,0", "--duration", "11"], [(1, 4), (5, 8), (9, 11)]),
    "yaw_to_fwd": (["--cmd-schedule", "0:0,0,1", "4:2,0,0", "7:4,0,0", "--duration", "10"], [(1, 4), (5, 7), (8, 10)]),
    "fwd_to_yaw": (["--cmd-schedule", "0:3,0,0", "3:0,0,1", "8:0,0,0", "--duration", "10"], [(1, 3), (4, 8), (8.5, 10)]),
    "slow_yaw": (["--cmd-vel", "0", "0", "0.3", "--duration", "10"], [(3, 10)]),
    "low_mu": (["--cmd-vel", "0", "0", "1", "--duration", "10", "--friction", "0.25"], [(3, 10)]),
    "mid_mu": (["--cmd-vel", "0", "0", "1", "--duration", "10", "--friction", "0.5"], [(3, 10)]),
    "payload": (["--cmd-vel", "0", "0", "1", "--duration", "10", "--payload-kg", "10"], [(3, 10)]),
    "rough": (["--cmd-vel", "0", "0", "0.6", "--duration", "10", "--terrain", "random_rough"], [(3, 10)]),
}


def run(lab, pol, name, s):
    out = os.path.join(OUT, f"{lab}_{name}_s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "tr", "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--out", out] + CASES[name][0]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(a, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, name, out


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(14) as ex:
    res = [f.result() for f in [ex.submit(run, lab, p, c, s) for lab, p in POL.items() for c in CASES for s in (0, 1)]]
rows = {}
for lab, name, out in res:
    try:
        mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception as e:                                       # noqa: BLE001
        print("failed", out, e)
        continue
    t = z["t"]
    t0 = 1.0
    segs = [float(np.abs(z["wz"][(t >= t0 + a) & (t < t0 + b)]).mean()) for a, b in CASES[name][1]]
    i0 = np.searchsorted(t, t0)
    dist = float(np.hypot(z["px"][-1] - z["px"][i0], z["py"][-1] - z["py"][i0]))
    rows.setdefault((lab, name), []).append(dict(fell=float(bool(mt.get("fell"))), sc=float(bool(mt.get("self_collision"))),
                                                 roll=float(np.degrees(np.abs(z["roll"])).max()),
                                                 pitch=float(np.degrees(np.abs(z["pitch"])).max()), segs=segs, dist=dist))
print("label        case        | falls sc | roll max pitch max | |wz| per segment          | end distance from start m")
for lab in POL:
    for name in CASES:
        r = rows.get((lab, name), [])
        if not r:
            continue
        segs = np.mean([x["segs"] for x in r], axis=0)
        print(f"{lab:12s} {name:11s} | {sum(x['fell'] for x in r):.0f} {sum(x['sc'] for x in r):.0f}      | "
              f"{max(x['roll'] for x in r):5.1f} {max(x['pitch'] for x in r):5.1f}         | "
              f"{' '.join(f'{v:4.2f}' for v in segs):25s} | {np.mean([x['dist'] for x in r]):.2f}")
