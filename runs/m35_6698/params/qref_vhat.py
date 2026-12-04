"""Flat-ground shake reference against the SAME speed estimate the teacher uses (Codex 254): Q = max |roll rate| + |pitch rate|
over the 6 frames, v = calib(m22 estimator) as in X6, on flat dashes at command 7 (launch + sprint), 0 ms and 20 ms, W33-35.
Prints p50 / p90 / p95 / p99 per 0.5 m/s bin of v, per model and pooled, and the pooled p95 knots for the speed-aware rule."""
import glob, os, sys
import numpy as np
import torch
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from x6teach import X6
est = torch.jit.load(os.path.join(H, "pk", "id", "final.pt"), map_location="cpu").base.estimator
cal = X6(torch.nn.Identity(), est, 1.0)
ARMS = ("m34_6399", "m26", "x6k3", "rt03", "rt3x", "g1", "adv90")
pool_q, pool_v = [], []
per = {}
for arm in ARMS:
    ds = [d for d in sorted(glob.glob(os.path.join(H, "rt_runs", arm, "subon_w3[345]_l*_s*")))
          if os.path.basename(d).count("_") == 3]                     # plain dashes only (no _push / _blk / _un suffix)
    Q, V = [], []
    for d in ds:
        f = os.path.join(d, "timeseries.npz")
        if not os.path.exists(f):
            continue
        X = np.load(f)["net_in"].astype(np.float32)
        h = X.shape[1] // 60
        av = X[:, 3 * h:6 * h] / 0.25
        q = np.max(np.abs(av[:, 0::3]) + np.abs(av[:, 1::3]), axis=1)
        with torch.no_grad():
            v = cal.calib(est(torch.from_numpy(X[:, 18:342]))[:, 0]).numpy()
        c = X[:, 3 * (h - 1)]
        m = c > 3.0                                                    # rule acts only on high commands
        Q.append(q[m]); V.append(v[m])
    if not Q:
        continue
    Q, V = np.concatenate(Q), np.concatenate(V)
    per[arm] = (len(ds), Q, V)
    pool_q.append(Q); pool_v.append(V)
Q, V = np.concatenate(pool_q), np.concatenate(pool_v)
edges = np.arange(0.0, 7.5, 0.5)
print("p95 of Q by v_hat bin (rad/s); columns = bins", " ".join(f"{a:.1f}" for a in edges[:-1]))
for arm, (n, q, v) in per.items():
    row = []
    for a in edges[:-1]:
        m = (v >= a) & (v < a + 0.5)
        row.append(f"{np.percentile(q[m], 95):4.2f}" if m.sum() > 30 else "  - ")
    print(f"  {arm:9s} ({n:2d} runs) " + " ".join(row))
print("pooled:")
kn = []
for a in edges[:-1]:
    m = (V >= a) & (V < a + 0.5)
    if m.sum() > 30:
        p = np.percentile(Q[m], [50, 90, 95, 99])
        print(f"  v {a:3.1f}-{a + 0.5:3.1f}: n {m.sum():6d}  p50 {p[0]:4.2f}  p90 {p[1]:4.2f}  p95 {p[2]:4.2f}  p99 {p[3]:4.2f}")
        kn.append((round(a + 0.25, 2), round(float(p[2]), 2)))
print("Q95 knots (bin centre, p95):", kn)
