"""Objective 1 diagnosis: which evaluator physics setting moves m17a's sprint toward the training simulator's speed.
Evaluator only (MuJoCo CPU, deterministic): flat, no noise, 0 ms, flipped braking, measured leg curve, 1 s settle +
10 s at the command; mean forward (body-frame) speed over 6-10 s after onset, as in the baseline.
Variants change ONE setting toward the training sim (5 ms step, implicitfast, impratio 10, 10 / 20 iterations), plus all."""
import glob, os, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
HERE = os.path.dirname(os.path.abspath(__file__))
PK = {"m17a": r"D:\inter iit\collab\sub_m15\m17a", "s3d": r"D:\inter iit\collab\submission_backup_s3d_2270"}
TRAIN = "integrator=implicitfast,impratio=10,iterations=10,ls_iterations=20,tolerance=1e-8"
VAR = {  # name: (timestep or None, XT_OPT)
    "E0_eval": (None, ""),
    "E1_step5ms": (0.005, ""),
    "E2_implicitfast": (None, "integrator=implicitfast"),
    "E3_impratio10": (None, "impratio=10"),
    "E4_iter10_ls20": (None, "iterations=10,ls_iterations=20,tolerance=1e-8"),
    "E5_step5ms_implicitfast": (0.005, "integrator=implicitfast"),
    "E6_all_training": (0.005, TRAIN),
}
CMDS = ("4", "7")


def run(job):
    model, var, c = job
    ts, opt = VAR[var]
    out = os.path.join(HERE, "opt", f"{model}_{var}_c{c}")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(PK[model], "final.pt"),
               "--deploy-cfg", os.path.join(PK[model], "deploy.yaml"), "--name", var, "--seed", "0", "--leg-curve", "measured",
               "--obs-noise", "0", "--no-plot", "--out", out, "--cmd-vel", c, "0", "0", "--duration", "10"]
        if ts:
            cmd += ["--sim-timestep", str(ts)]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "OMP_NUM_THREADS": "2"}
        if opt:
            env["XT_OPT"] = opt
        r = subprocess.run(cmd, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
        if not f:
            return job, None, (r.stderr or r.stdout)[-300:]
    z = np.load(f[0]); t = z["t"]
    on = t[np.nonzero(z["cmd_vx"] > 0)[0][0]]; s = t - on
    late = (s >= 6) & (s < 10)
    return job, dict(late=float(z["vx"][late].mean()), peak=float(z["vx"][(s >= 0) & (s < 10)].max()),
                     h=float(z["height"][late].mean()), wsat=float(z["wheel_sat"][late].mean()),
                     lsat=float(z["leg_sat"][late].mean())), ""


jobs = [(m, v, c) for m in PK for v in VAR for c in CMDS if not (m == "s3d" and v not in ("E0_eval", "E1_step5ms", "E6_all_training"))]
with ThreadPoolExecutor(3) as ex:
    res = list(ex.map(run, jobs))
print("training sim reference (mjlab): m17a cmd 7 late 6.48-6.50, cmd 4 late 3.87-3.89; s3d cmd 7 6.08-6.14, cmd 4 3.32-3.33")
print(f"{'model':5s} {'variant':26s} {'cmd':>3s}  {'late mean':>9s} {'peak':>6s} {'height':>6s} {'wheel sat':>9s} {'leg sat':>7s}")
for (m, v, c), r, e in res:
    if r is None:
        print(m, v, c, "ERR", e); continue
    print(f"{m:5s} {v:26s} {c:>3s}  {r['late']:9.3f} {r['peak']:6.3f} {r['h']:6.3f} {r['wsat']:9.2f} {r['lsat']:7.2f}")
