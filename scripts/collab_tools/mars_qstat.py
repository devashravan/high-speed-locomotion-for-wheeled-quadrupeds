"""Mars side (30 Nov, no training): how much does the trunk shake in each regime? For the "calm whenever slow" teacher
the shake measure is Q = largest (|roll rate| + |pitch rate|) over the last 6 control steps. This runs a few single
scenarios with the time series on, flipped braking law, and prints percentiles of Q (from the logged roll / pitch,
differenced at 50 Hz) for the launch (first 3 s) and for the rest of the run.
Usage (~/claude_stab): qstat.py <out_dir> <label>=<jit> [...]     cases are fixed below"""
import concurrent.futures as cf
import os
import subprocess
import sys

import numpy as np

H = os.path.expanduser("~/claude_stab")
EV, PY = f"{H}/rith", os.path.expanduser("~/venvs/dhav/bin/python")
OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
SEL = os.environ.get("XT_QS_CASES", "").split()
CASES = {                                   # name: (forward command, latency ms, extra args)
    "flat_c7": ("7", "0", "--distance 100"),
    "flat_c7_lat30": ("7", "30", "--distance 100"),
    "flat_c4.5": ("4.5", "0", "--distance 60"),
    "flat_c3.5": ("3.5", "0", "--distance 50"),
    "flat_c2.5": ("2.5", "0", "--distance 40"),
    "uneven8_c7": ("7", "0", "--distance 60 --terrain uneven --terrain-height 0.08"),
    "uneven8_c4.5": ("4.5", "0", "--distance 60 --terrain uneven --terrain-height 0.08"),
    "uneven8_c3.5": ("3.5", "0", "--distance 50 --terrain uneven --terrain-height 0.08"),
    "uneven4_c3.5": ("3.5", "0", "--distance 50 --terrain uneven --terrain-height 0.04"),
    "bars_c3.5": ("3.5", "0", "--distance 40 --terrain bars --terrain-height 0.10"),
    "blocks_c3.5": ("3.5", "0", "--distance 40 --terrain blocks --terrain-height 0.10"),
}


def run(lab, pol, name):
    cmd, lag, extra = CASES[name]
    out = os.path.join(OUT, lab, name)
    os.makedirs(out, exist_ok=True)
    a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", name, "--out", out, "--leg-curve", "measured",
         "--no-plot", "--seed", "1", "--obs-noise", "1", "--noise-seed", "0", "--heading-hold", "line",
         "--latency-ms", lag, "--cmd-vel", cmd, "0", "0"] + extra.split()
    env = {**os.environ, "PYTHONPATH": EV, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1",
           "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1", "XT_LEG_BRAKE": "mirror"}
    with open(out + ".log", "w") as lg:
        subprocess.run(a, cwd=EV, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, name, os.path.join(out, "timeseries.npz")


def q_of(z):
    t = z["t"]
    dt = float(np.median(np.diff(t)))
    rr = np.abs(np.diff(z["roll"], prepend=z["roll"][0])) / dt
    pr = np.abs(np.diff(z["pitch"], prepend=z["pitch"][0])) / dt
    out = {}
    for nm, s in (("both", rr + pr), ("pitch", pr)):
        q = np.array([s[max(0, i - 5):i + 1].max() for i in range(len(s))])
        out[nm] = q
    return t, out, z["vx"]


CASES.update({"flat_c7_lat10": ("7", "10", "--distance 100"), "flat_c7_lat20": ("7", "20", "--distance 100")})
jobs = [(lab, pol, n) for lab, pol in POL.items() for n in CASES if not SEL or n in SEL]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("XT_JOBS", "4"))) as ex:
    res = list(ex.map(lambda j: run(*j), jobs))
print("Q = largest (|roll rate| + |pitch rate|) over 6 steps, rad/s; 'p' = pitch rate only. Percentiles 50 / 90 / 99 / max")
print(f"{'case':16s} | {'v mean':>6s} | launch (t < 3 s): both, pitch                 | after 3 s: both, pitch")
for lab, name, f in res:
    if not os.path.exists(f):
        print(f"{name:16s} | no time series (see {f[:-15]}.log)")
        continue
    z = np.load(f)
    t, q, vx = q_of(z)
    a, b = t < 3.0, t >= 3.0
    pc = lambda v: " ".join(f"{np.percentile(v, p):4.1f}" for p in (50, 90, 99)) + f" {v.max():4.1f}" if len(v) else "-"   # noqa: E731
    print(f"{name:16s} | {vx[b].mean() if b.any() else float('nan'):6.2f} | {pc(q['both'][a])} , p {pc(q['pitch'][a])} | "
          f"{pc(q['both'][b])} , p {pc(q['pitch'][b])}")
