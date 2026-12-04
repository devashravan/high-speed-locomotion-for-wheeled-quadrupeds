"""Calibration of m22's speed estimate for the T4 gate: E[true vx | v_hat] in v_hat bins, pooled over m26 / model_5500 /
g1 dashes at W 33-34 (seeds 0-2, 0 ms, from the command step on) and the steady-command runs are not logged here.
Also reports the spread (std of vx in each bin) so the gate's dead band can be sized. Prints knots for t4teach.py."""
import glob, os
import numpy as np
import torch

H = r"D:\inter iit\collab\obj5"
m22 = torch.jit.load(os.path.join(H, "pk", "id", "final.pt"), map_location="cpu").base
V, X = [], []
for arm, W in (("m26", 34), ("x5500", 34), ("g1", 34), ("g1", 33), ("m26", 34)):
    for s in (0, 1, 2):
        f = glob.glob(os.path.join(H, "rt_runs", arm, f"subon_w{W}_l0_s{s}", "**", "timeseries.npz"), recursive=True)
        if not f:
            continue
        z = dict(np.load(f[0]))
        t0 = float(z["t"][np.argmax(z["cmd_vx"] > 0.1)])
        m = z["t"] >= t0
        x = torch.tensor(z["net_in"][m], dtype=torch.float32)
        with torch.no_grad():
            v = m22.estimator(x[:, 18:342]).numpy()[:, 0]
        V.append(v); X.append(z["vx"][m])
V, X = np.concatenate(V), np.concatenate(X)
print(f"{len(V)} samples")
edges = np.arange(0.0, 6.01, 0.5)
knots = [(0.0, 0.0)]
for lo, hi in zip(edges[:-1], edges[1:]):
    b = (V >= lo) & (V < hi)
    if b.sum() >= 20:
        knots.append((float(V[b].mean()), float(X[b].mean())))
        print(f"  v_hat {lo:.1f}-{hi:.1f}: n {b.sum():5d}  mean v_hat {V[b].mean():.2f}  mean vx {X[b].mean():.2f}  std vx {X[b].std():.2f}")
print("KNOTS =", [(round(a, 3), round(b, 3)) for a, b in knots])
