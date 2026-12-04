"""Quiet-ground rule audit on an evaluator run (timeseries.npz): shake Q = largest |roll rate| + |pitch rate| over the six
stored frames (as qcalm.py: angular velocity obs / 0.25), m22's speed estimate v_hat (pk/id .base.estimator, mirror-avg
not needed for an audit), trunk vx. Reports, from 3 s after the command: share of time Q above 1.1 / 1.5 / 2.0 / 3.0, mean
vx by Q bin, mean vx and v_hat overall, and the share of time the qcalm gate would be ON (Q above its threshold while
v_hat < 4.4) with the speed there. Usage: python q_trace.py <run dir> [...]"""
import os, sys
import numpy as np
import torch
H = os.path.dirname(os.path.abspath(__file__))
est = torch.jit.load(os.path.join(H, "pk", "id", "final.pt"), map_location="cpu").base.estimator
for d in sys.argv[1:]:
    z = np.load(os.path.join(d, "timeseries.npz"))
    X, t, vx, cmd = z["net_in"], z["t"], z["vx"], z["cmd_vx"]
    h = X.shape[1] // 60
    av = X[:, 3 * h:6 * h] / 0.25
    q = np.max(np.abs(av[:, 0::3]) + np.abs(av[:, 1::3]), axis=1)
    with torch.no_grad():
        vh = est(torch.tensor(X[:, 18:342], dtype=torch.float32))[:, 0].numpy()
    k0 = int(np.argmax(cmd > 0.1)); m = t > t[k0] + 3.0
    thr = 1.1 + (2.0 - 1.1) * np.clip((vh - 2.9) / (3.5 - 2.9), 0, 1)
    gate = (q > thr) & (vh < 4.4)
    bins = [0, 1.1, 1.5, 2.0, 3.0, 99]
    parts = []
    for a, b in zip(bins[:-1], bins[1:]):
        s = m & (q >= a) & (q < b)
        parts.append(f"Q {a:g}-{b:g}: {100 * s.sum() / max(m.sum(), 1):4.1f}% vx {vx[s].mean() if s.any() else np.nan:4.2f}")
    print(f"== {d}\n   vx mean {vx[m].mean():.2f}  v_hat mean {vh[m].mean():.2f}  Q median {np.median(q[m]):.2f} | "
          f"qcalm gate ON {100 * gate[m].mean():.1f}% of the time (vx there {vx[m & gate].mean() if (m & gate).any() else np.nan:.2f})\n   "
          + " | ".join(parts))
