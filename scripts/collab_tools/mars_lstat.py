"""Mars side (30 Nov, no training): which signal says "the sprint is on" for the 6.5 m/s model (m2a)? The wheel-speed
switch of the "calm whenever slow" teacher never opens on m2a (stuck at 5.07 m/s). Candidates, all readable from the 6
stored frames: mean wheel speed, leg activity A = largest |thigh speed| (and |knee speed|) over the last 6 control
steps and the four legs. Single scenarios with the physics-substep logger (scripts/eval_scenario_dhav1w_sub.py),
flipped braking, sampled at 50 Hz. Percentiles 5 / 50 / 95 after 3 s.
Usage (~/claude_stab): lstat.py <out_dir> <label>=<jit> [...]   env XT_LS_CASES = names from CASES"""
import concurrent.futures as cf
import os
import subprocess
import sys

import numpy as np

H = os.path.expanduser("~/claude_stab")
RITH, PY = f"{H}/rith", os.path.expanduser("~/venvs/dhav/bin/python")
OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
CASES = {                                   # name: (forward command, latency ms, extra args)
    "flat_c7": ("7", "0", "--distance 100"),
    "flat_c7_lat30": ("7", "30", "--distance 100"),
    "flat_c6": ("6", "0", "--distance 80"),
    "flat_c5.5": ("5.5", "0", "--distance 80"),
    "flat_c5": ("5", "0", "--distance 70"),
    "flat_c3.5": ("3.5", "0", "--distance 50"),
    "flat_c2.5": ("2.5", "0", "--distance 40"),
    "uneven8_c3": ("3", "0", "--distance 50 --terrain uneven --terrain-height 0.08"),
    "bars_c3": ("3", "0", "--distance 40 --terrain bars --terrain-height 0.10"),
    "blocks_c3": ("3", "0", "--distance 40 --terrain blocks --terrain-height 0.10"),
    "step_c3": ("3", "0", "--distance 40 --terrain step --terrain-height 0.10"),
}
SEL = os.environ.get("XT_LS_CASES", "").split()


def run(lab, pol, name):
    cmd, lag, extra = CASES[name]
    out = os.path.join(OUT, lab, name)
    sub = os.path.join(out, "sub.npz")
    os.makedirs(out, exist_ok=True)
    a = [PY, "scripts/eval_scenario_dhav1w_sub.py", "--policy", pol, "--name", name, "--out", out, "--leg-curve", "measured",
         "--no-plot", "--seed", "1", "--obs-noise", "1", "--noise-seed", "0", "--heading-hold", "line",
         "--latency-ms", lag, "--cmd-vel", cmd, "0", "0"] + extra.split()
    env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
           "PYTHONUTF8": "1", "XT_LEG_BRAKE": "mirror", "XT_EVAL_SUB": sub}
    with open(out + ".log", "w") as lg:
        subprocess.run(a, cwd=RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, name, sub


jobs = [(lab, pol, n) for lab, pol in POL.items() for n in CASES if not SEL or n in SEL]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("XT_JOBS", "4"))) as ex:
    res = list(ex.map(lambda j: run(*j), jobs))
pc = lambda v: " ".join(f"{np.percentile(v, p):5.1f}" for p in (5, 50, 95))      # noqa: E731
print("after 3 s, 50 Hz samples; A = largest value over the last 6 steps and the four legs; rad/s; percentiles 5 / 50 / 95")
print(f"{'policy':6s} {'case':14s} | {'v mean':>6s} | mean wheel speed  | A thigh           | B (quietest leg) 5/50/95, max | launch (t<3 s)")
for lab, name, f in res:
    if not os.path.exists(f):
        print(f"{lab:6s} {name:14s} | no sub log")
        continue
    z = np.load(f)
    dt = float(z["sim_dt"])
    k = max(1, int(round(0.02 / dt)))
    t, dq, bv = z["t"][::k], z["dq"][::k], z["base_v"][::k, 0]
    wm = dq[:, [3, 7, 11, 15]].mean(axis=1)
    th = np.abs(dq[:, [1, 5, 9, 13]]).max(axis=1)
    kn = np.abs(dq[:, [2, 6, 10, 14]]).max(axis=1)
    roll = lambda s: np.array([s[max(0, i - 5):i + 1].max() for i in range(len(s))])   # noqa: E731
    at, ak = roll(th), roll(kn)
    # B = the QUIETEST leg's own largest |thigh speed| over the last 6 steps: in a trot all four thighs swing, a bump
    # kicks one axle at a time
    bt = np.min(np.stack([roll(np.abs(dq[:, j])) for j in (1, 5, 9, 13)], axis=1), axis=1)
    b, a = t >= 3.0, t < 3.0
    if not b.any():
        print(f"{lab:6s} {name:14s} | run shorter than 3 s")
        continue
    print(f"{lab:6s} {name:14s} | {bv[b].mean():6.2f} | {pc(wm[b])} | {pc(at[b])} | B {pc(bt[b])} max {bt[b].max():4.1f} | "
          f"launch wheel p95 {np.percentile(wm[a], 95):5.1f}, B p95 {np.percentile(bt[a], 95):4.1f} max {bt[a].max():4.1f}")
