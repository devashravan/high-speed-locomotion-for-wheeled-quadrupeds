"""Objective 5 step 3: calibrate the gsat gate on real traces. Runs a 100 m dash (laptop evaluator, policy input dumped)
for a policy at a wheel limit W, then prints the gate signals (rho, acc, deficit, swing) and the body speed over time.
Usage: python gsat_probe.py <label> <policy_dir> <W> [seed]"""
import glob, os, subprocess, sys
import numpy as np
import torch

PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
H = os.path.dirname(os.path.abspath(__file__))
lab, pkg, W = sys.argv[1], sys.argv[2], sys.argv[3]
seed = sys.argv[4] if len(sys.argv) > 4 else "0"
out = os.path.join(H, "gsat_runs", f"{lab}_w{W}_s{seed}")
if not glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True):
    env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "XT_DUMP_OBS": "1", "OMP_NUM_THREADS": "2"}
    if W != "40":
        env["XT_WHEEL_W"] = W
    subprocess.run([PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", os.path.join(pkg, "final.pt"), "--deploy-cfg",
                    os.path.join(pkg, "deploy.yaml"), "--name", "dash", "--seed", seed, "--noise-seed", seed, "--obs-noise", "1",
                    "--leg-curve", "measured", "--no-plot", "--out", out, "--cmd-vel", "7", "0", "0", "--distance", "100",
                    "--heading-hold", "line", "--latency-ms", "0"], cwd=EV, env=env, capture_output=True)
f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)[0]
with np.load(f) as zz:
    z = {k: zz[k] for k in zz.files}
X = torch.tensor(z["net_in"])
h = X.shape[1] // 60
n = X.shape[0]
wh, th = [3, 7, 11, 15], [1, 5, 9, 13]
w = X[:, 25 * h:41 * h].reshape(n, h, 16)[:, :, wh] * 20.0
la = X[:, 41 * h:57 * h].reshape(n, h, 16)[:, :, wh] * 5.0
jp = X[:, 9 * h:25 * h].reshape(n, h, 16)[:, :, th]
wn = w[:, -1]
rho = (0.5 * (la[:, -1] - wn) / (14.0 * torch.clamp(1 - wn.abs() / 45.0, 0.05, 1.0))).mean(1)
acc = (w[:, -1].mean(1) - w[:, 0].mean(1)) / 0.1
dfc = X[:, 3 * (h - 1)] - 0.086 * wn.mean(1)
swing = (jp.max(1)[0] - jp.min(1)[0]).mean(1)
t = z["t"]
print(f"{lab} W {W}: time {z['t'][-1]:.2f} s, peak {z['vx'].max():.2f}")
print("   t     vx   wheel  rho    acc   deficit swing")
for T in np.arange(0.5, min(12.0, t[-1]), 0.5):
    k = (t >= T) & (t < T + 0.5)
    print(f"{T:5.1f} {z['vx'][k].mean():5.2f} {wn.mean(1)[k].mean():6.1f} {rho[k].mean():5.2f} {acc[k].mean():6.1f} {dfc[k].mean():6.2f}  {swing[k].mean():.3f}")
