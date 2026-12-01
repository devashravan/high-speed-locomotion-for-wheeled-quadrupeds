"""Mars: what happens after a side push at top command (battery case D:max_left = 100 m dash at the command limit,
heading hold on the line, 250 N for 0.1 s). One run per policy with the time series kept; prints the evaluator's own
push line and the time course every 0.2 s from 1 s before the push to 4.5 s after it:
forward speed, lateral speed, velocity error against the command, yaw command, yaw rate, lateral offset, roll.
Usage (in ~/claude_stab): pushdiag.py <out_dir> <label>=<jit> [...]     env XT_PD_SIDE=left|right, XT_PD_LAG=0, XT_PD_SEED=0
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

H = os.path.expanduser("~/claude_stab")
RITH, PY = f"{H}/rith", os.path.expanduser("~/venvs/dhav/bin/python")
OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
SIDE, LAG, SEED = os.environ.get("XT_PD_SIDE", "left"), os.environ.get("XT_PD_LAG", "0"), os.environ.get("XT_PD_SEED", "0")


def run(item):
    lab, pol = item
    out = os.path.join(OUT, lab)
    os.makedirs(out, exist_ok=True)
    a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "pd", "--out", out, "--leg-curve", "measured",
         "--no-plot", "--seed", "0", "--obs-noise", "1", "--noise-seed", SEED, "--heading-hold", "line",
         "--latency-ms", LAG, "--cmd-vel", "max", "0", "0", "--distance", "100",
         "--push-force", "250", "--push-dur", "0.1", "--push-side", SIDE]
    env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
           "PYTHONUTF8": "1"}
    with open(out + ".log", "w") as lg:
        subprocess.run(a, cwd=RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, out


def find_npz(out):
    for r, _, fs in os.walk(out):
        for f in fs:
            if f == "timeseries.npz":
                return os.path.join(r, f)
    return None


with ThreadPoolExecutor(max_workers=6) as ex:
    done = list(ex.map(run, POL.items()))
for lab, out in done:
    print(f"== {lab}  (push from the {SIDE}, delay {LAG} ms, noise seed {SEED})")
    for ln in open(out + ".log", errors="replace"):
        if "recovered in" in ln or "push" in ln.lower() and "N" in ln and "s:" in ln or "Traceback" in ln or "Error" in ln:
            print("   " + ln.strip()[:200])
    p = find_npz(out)
    if p is None:
        print("   no timeseries.npz; last log lines:")
        for ln in open(out + ".log", errors="replace").read().splitlines()[-6:]:
            print("   " + ln[:200])
        continue
    z = np.load(p)
    keys = set(z.files)
    t = z["t"]
    need = ("vx", "vy", "wz", "cmd_vx", "cmd_wz")
    if not all(k in keys for k in need):
        print("   keys:", sorted(keys)[:60])
        continue
    cmd_wz = z["cmd_wz"]
    # the push time: taken from the log if printed, else the first jump of the lateral speed
    tp = None
    for ln in open(out + ".log", errors="replace"):
        if "push" in ln.lower() and " at " in ln and " s" in ln:
            try:
                tp = float(ln.split(" at ")[1].split()[0])
                break
            except Exception:
                pass
    if tp is None:
        dvy = np.abs(np.diff(z["vy"]))
        tp = float(t[int(np.argmax(dvy[t[:-1] > 2.0])) + int(np.sum(t[:-1] <= 2.0))])
    verr = np.hypot(z["vx"] - z["cmd_vx"], z["vy"] - (z["cmd_vy"] if "cmd_vy" in keys else 0.0))
    pre = (t >= tp - 1.0) & (t < tp)
    tol = max(0.2, 1.5 * float(verr[pre].mean()))
    print(f"   push at about t = {tp:.2f} s; mean velocity error in the second before {verr[pre].mean():.2f} m/s -> "
          f"tolerance {tol:.2f} m/s; forward speed before {z['vx'][pre].mean():.2f}")
    py = z["py"] if "py" in keys else np.zeros_like(t)
    roll = np.degrees(z["roll"]) if "roll" in keys else np.zeros_like(t)
    print("    t-push |  vx   |  vy   | v err | in tol | yaw cmd | yaw rate | lateral m | roll deg")
    for a in np.arange(-1.0, 4.6, 0.2):
        m = (t >= tp + a) & (t < tp + a + 0.2)
        if not m.any():
            break
        print(f"    {a:+5.1f}  | {z['vx'][m].mean():5.2f} | {z['vy'][m].mean():+5.2f} | {verr[m].max():5.2f} | "
              f"{'yes' if verr[m].max() <= tol else ' no'}    | {cmd_wz[m].mean():+6.2f}  | {z['wz'][m].mean():+6.2f}   | "
              f"{(py[m].mean() - py[pre].mean()):+6.2f}    | {np.abs(roll[m]).max():5.1f}")
