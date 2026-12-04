"""Check my knee limit formula against the evaluator's logged limits (sub.npz, mirror braking):
L(dq) = 2 * clamp(53.34 - 0.9759 wm - 0.04997 wm^2, 0, 38.71), wm = 2 |dq|, both directions (mirror).
Also checks the PD request tau_des = 40 (target - q) - 1 dq with target = default + 0.25 action (action held per policy
step, from timeseries) on the rear knees."""
import os, sys
import numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else r"D:\inter iit\collab\obj5\rt_runs\x5500\subon_w34_l0_s1"
s = np.load(os.path.join(d, "sub.npz"))
z = np.load(os.path.join(d, "timeseries.npz"))
for k in (2, 10):
    dq = s["dq"][:, k]
    wm = 2.0 * np.abs(dq)
    L = 2.0 * np.clip(53.34 - 0.9759 * wm - 0.04997 * wm * wm, 0.0, 38.71)
    hi, lo = s["tau_hi"][:, k], s["tau_lo"][:, k]
    print(f"knee col {k}: |hi - L| max {np.abs(hi - L).max():.4f}  |-lo - L| max {np.abs(-lo - L).max():.4f}  (n {len(dq)})")
# PD check: map each physics step to the policy step whose action is applied
t_s, t_p = s["t"], z["t"]
idx = np.clip(np.searchsorted(t_p, t_s, side="right") - 1, 0, len(t_p) - 1)
DEF = {10: -1.37528, 14: -1.37528}
for k in (10, 14):
    for lag in (0, 1, 2):
        a = z["actions"][np.clip(idx - lag, 0, None), k]
        tgt = DEF[k] + 0.25 * a
        req = 40.0 * (tgt - s["q"][:, k]) - 1.0 * s["dq"][:, k]
        print(f"rear knee col {k} action lag {lag}: |req - tau_des| median {np.median(np.abs(req - s['tau_des'][:, k])):.4f}")
