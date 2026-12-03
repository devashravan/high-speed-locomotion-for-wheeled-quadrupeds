"""Slope runs as xt_list (10 s from standing, measured leg curve, flipped braking, noise 1, gravity tilted along +x).
Usage: python slope_run.py label=pkg_dir [...]   env: SR_TILT="15 25" SR_CMD="3 7" SR_JOBS=2 SR_SEED=0
Prints per run: peak vx, mean of the last 40 %, thigh rate (leg use), pitch, self-contact, fell.
"""
import os, sys, glob, itertools, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
HERE = os.path.dirname(os.path.abspath(__file__))
TILTS = os.environ.get("SR_TILT", "15 25").split()
CMDS = os.environ.get("SR_CMD", "3 7").split()
SEED = os.environ.get("SR_SEED", "0")


def job(a):
    lab, pkg, tilt, c = a
    out = os.path.join(HERE, "out", lab, f"t{tilt}_c{c}_s{SEED}")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        vx, vy, wz = (c.split(",") + ["0", "0"])[:3] if "," in c else (c, "0", "0")
        cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(pkg, "final.pt"),
               "--deploy-cfg", os.path.join(pkg, "deploy.yaml"), "--name", "sr", "--seed", SEED, "--leg-curve", "measured",
               "--obs-noise", "1", "--noise-seed", SEED, "--no-plot", "--out", out, "--cmd-vel", vx, vy, wz, "--duration", "10"]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "3",
               "XT_SLOPE_TILT": tilt}
        r = subprocess.run(cmd, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
        if not f:
            return a, None, (r.stderr or r.stdout)[-300:]
    z = np.load(f[0]); t = z["t"]; m = t >= t[-1] * 0.6
    ax = 0 if "," not in c or float(c.split(",")[0]) != 0 else 1
    v = z["vx"] if ax == 0 else z["vy"]
    return a, dict(pk=v.max() if float(c.split(",")[0]) >= 0 else v.min(), mean=v[m].mean(),
                   th=np.abs(z["jvel"][m][:, 1::4]).mean(), pitch=np.degrees(z["pitch"][m].mean()),
                   self=int(z["self_contacts"].max() > 0), fell=int(t[-1] < 9.5)), ""


pk = [v.split("=", 1) for v in sys.argv[1:]]
jobs = [(l, p, t, c) for (l, p), t, c in itertools.product(pk, TILTS, CMDS)]
with ThreadPoolExecutor(int(os.environ.get("SR_JOBS", "2"))) as ex:
    res = list(ex.map(job, jobs))
print("label        tilt cmd      peak   mean  thigh-rate pitch  self fell")
for a, r, e in res:
    if r is None:
        print(f"{a[0]:12s} {a[2]:>4s} {a[3]:7s} ERR {e}")
    else:
        print(f"{a[0]:12s} {a[2]:>4s} {a[3]:7s} {r['pk']:6.2f} {r['mean']:6.2f}  {r['th']:6.2f}   {r['pitch']:5.1f}  {r['self']}    {r['fell']}")
