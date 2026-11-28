"""Turning / lateral / transition preservation check (ChatGPT Round 79, for T2 vs its control vs the parent). Judge-style
evaluator, measured leg law, obs-noise 1, noise seeds 0-1, heading hold off, settle 1 s, 8 s each:
  pure yaw wz = +-0.4, +-0.8, +-1.0; rolling turns vx 0.5 / 1 / 2 with wz +-0.5; lateral vy +-0.2, +-0.5;
  transitions: turn -> straight (vx 1, wz 0.8 for 4 s then wz 0) and straight -> turn (the reverse).
Per case: held (last 4 s) wz / vy / vx against the command (error), falls, self-contact; then per-family mean absolute
error per policy. Usage (Mars ~/claude_stab): turn_check.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
CASES = [(f"yaw{w:+.1f}", "yaw", ["--cmd-vel", "0", "0", str(w)]) for w in (0.4, -0.4, 0.8, -0.8, 1.0, -1.0)] + \
        [(f"roll{v}_{w:+.1f}", "roll", ["--cmd-vel", str(v), "0", str(w)]) for v in (0.5, 1.0, 2.0) for w in (0.5, -0.5)] + \
        [(f"lat{y:+.1f}", "lat", ["--cmd-vel", "0", str(y), "0"]) for y in (0.2, -0.2, 0.5, -0.5)] + \
        [("t2s", "trans", ["--cmd-schedule", "0:1,0,0.8", "4:1,0,0"]), ("s2t", "trans", ["--cmd-schedule", "0:1,0,0", "4:1,0,0.8"])]


def run(lab, pol, name, fam, args, ns):
    out = os.path.join(OUT, f"{lab}_{name}_n{ns}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", name, "--leg-curve", "measured", "--no-plot",
               "--seed", "0", "--noise-seed", str(ns), "--obs-noise", "1", "--heading-hold", "off", "--settle-s", "1",
               "--duration", "8", "--out", out] + args
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, name, fam, out


def score(out):
    try:
        m = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception:                                       # noqa: BLE001
        return None
    t = z["t"]
    s = t >= t[-1] - 4.0
    e = {k: float(np.mean(np.abs(z[k][s] - z[f"cmd_{k}"][s]))) for k in ("vx", "vy", "wz")}
    e.update(fell=bool(m["fell"]), self=bool(m["self_collision"]))
    return e


os.makedirs(OUT, exist_ok=True)
jobs = [(lab, pol, n, f, a, ns) for lab, pol in POL.items() for n, f, a in CASES for ns in (0, 1)]
with cf.ThreadPoolExecutor(6) as ex:
    done = [f.result() for f in [ex.submit(run, *j) for j in jobs]]
res = {}
for lab, name, fam, out in done:
    r = score(out)
    if r:
        res.setdefault(lab, {}).setdefault(fam, []).append(r)
print("label".ljust(18) + "  family: |wz err| |vy err| |vx err| falls self")
for lab, g in res.items():
    for fam, rows in g.items():
        mean = lambda k: np.mean([r[k] for r in rows])       # noqa: E731
        print(f"{lab:18s}  {fam:5s}: {mean('wz'):.3f} {mean('vy'):.3f} {mean('vx'):.3f}  {sum(r['fell'] for r in rows)} {sum(r['self'] for r in rows)}  (n={len(rows)})")
