"""Flat-ground shake reference Qref(v): Q (max |roll rate| + |pitch rate| over the 6 frames) by trunk-speed bin on flat 0 ms
dashes (several models / seeds), median and 90th percentile per 0.5 m/s bin, from timeseries.npz. Prints a table to use
as the 'normal shake at this speed' baseline of a speed-aware quiet-ground rule."""
import glob, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
runs = []
for arm in ("m34_6399", "m26", "x6k3", "rt03", "rt3x"):
    runs += sorted(glob.glob(os.path.join(H, "rt_runs", arm, "subon_w34_l0_s[0-9]")))
Q, V = [], []
for d in runs:
    z = np.load(os.path.join(d, "timeseries.npz"))
    X, vx = z["net_in"], z["vx"]
    h = X.shape[1] // 60
    av = X[:, 3 * h:6 * h] / 0.25
    Q.append(np.max(np.abs(av[:, 0::3]) + np.abs(av[:, 1::3]), axis=1)); V.append(vx)
Q, V = np.concatenate(Q), np.concatenate(V)
print(f"{len(runs)} flat runs, {len(Q)} policy steps")
for a in np.arange(0.0, 7.0, 0.5):
    m = (V >= a) & (V < a + 0.5)
    if m.sum() > 20:
        print(f"  vx {a:3.1f}-{a + 0.5:3.1f}: n {m.sum():5d}  Q median {np.median(Q[m]):4.2f}  p90 {np.percentile(Q[m], 90):4.2f}"
              f"  p99 {np.percentile(Q[m], 99):4.2f}")
