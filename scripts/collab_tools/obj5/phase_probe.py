"""Gear-3 step 0 (4 Dec): can the policy's own 6-frame proprioceptive window tell the stride phase?
From sub.npz (physics rate) build the 50 Hz policy-like observation: joint pos (16, wheels' pos dropped -> 12 legs),
joint vel (16), projected gravity (3), body angular velocity (3); stack the last 6 frames (oldest..newest, 0.10 s span).
Target = stride phase of FL (0 at each FL touchdown, linear to the next), encoded as (cos, sin). Ridge regression trained on
the first 70 % of the sprint strides of all given runs, scored on the last 30 %: circular error (deg) median / p90, and the
same with only the newest frame (history value). Usage: python phase_probe.py <run dir> [...] [--t0 6]"""
import os, sys
import numpy as np
args = [a for a in sys.argv[1:] if not a.startswith("--")]
T0 = float(sys.argv[sys.argv.index("--t0") + 1]) if "--t0" in sys.argv else 6.0
H = 6
def feats(z):
    t = z["t"]; dt = float(np.median(np.diff(t))); step = int(round(0.02 / dt))
    idx = np.arange(0, len(t), step)
    q = z["q"]; dq = z["dq"]; R = z["base_R"]; w = z["base_w"]
    leg = [i for i in range(16) if i % 4 != 3]
    g = np.einsum("nji,j->ni", R, np.array([0, 0, -1.0]))          # gravity in body frame = R^T g
    wb = np.einsum("nji,nj->ni", R, w)                               # base_w assumed world -> body
    o = np.concatenate([q[:, leg], dq, g, wb], axis=1)[idx]
    F = z["F"]; k = max(1, int(round(0.025 / dt)))
    fz = np.convolve(F[:, 0, 2], np.ones(k) / k, mode="same") > 20.0
    td = np.where(np.diff(fz.astype(int)) == 1)[0] + 1
    ph = np.full(len(t), np.nan)
    for a, b in zip(td[:-1], td[1:]):
        ph[a:b] = np.arange(b - a) / (b - a)
    ph = ph[idx]; tt = t[idx]
    X, Y, X1 = [], [], []
    for i in range(H - 1, len(idx)):
        if tt[i] < t[0] + T0 or np.isnan(ph[i]):
            continue
        X.append(o[i - H + 1:i + 1].ravel()); X1.append(o[i]); Y.append(ph[i])
    return np.array(X), np.array(X1), np.array(Y)
def fit(Xtr, Ytr, Xte, Yte, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd; B = (Xte - mu) / sd
    T = np.stack([np.cos(2 * np.pi * Ytr), np.sin(2 * np.pi * Ytr)], 1)
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ T)
    P = B @ W
    e = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(P[:, 1], P[:, 0]) - 2 * np.pi * Yte)))))
    return np.median(e), np.percentile(e, 90)
tr, te = [], []
for d in args:
    X, X1, Y = feats(np.load(os.path.join(d, "sub.npz"), allow_pickle=True))
    n = int(0.7 * len(Y))
    tr.append((X[:n], X1[:n], Y[:n])); te.append((X[n:], X1[n:], Y[n:]))
cat = lambda L, j: np.concatenate([x[j] for x in L])
m6 = fit(cat(tr, 0), cat(tr, 2), cat(te, 0), cat(te, 2))
m1 = fit(cat(tr, 1), cat(tr, 2), cat(te, 1), cat(te, 2))
print(f"phase probe on {len(args)} runs, {len(cat(tr, 2))} train / {len(cat(te, 2))} test samples (50 Hz sprint)")
print(f"  6-frame window: circular phase error median {m6[0]:.1f} deg, p90 {m6[1]:.1f} deg  (one stride = 360 deg)")
print(f"  newest frame  : median {m1[0]:.1f} deg, p90 {m1[1]:.1f} deg")
