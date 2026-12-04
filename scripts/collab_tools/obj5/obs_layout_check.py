"""Verify the policy-input layout used by the wrappers (term-major, 6 frames x 60): joint_pos block x[:, 9h:25h] (is it
q - default, scale 1?), joint_vel block x[:, 25h:41h] (x 0.05?), last_action x[:, 41h:57h]; newest frame = last of each
term. Compares the newest frame against timeseries jpos / jvel / actions of the SAME policy step (the evaluator logs
net_in, jpos, jvel, actions per policy step; obs noise is on, so expect noise-size differences)."""
import os, sys
import numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else r"D:\inter iit\collab\obj5\rt_runs\x5500\subon_w34_l0_s1"
z = np.load(os.path.join(d, "timeseries.npz"))
X, q, dq, act = z["net_in"], z["jpos"], z["jvel"], z["actions"]
h = X.shape[1] // 60
DEF = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0])
jp = X[:, 9 * h:25 * h].reshape(-1, h, 16)[:, h - 1]
jv = X[:, 25 * h:41 * h].reshape(-1, h, 16)[:, h - 1]
la = X[:, 41 * h:57 * h].reshape(-1, h, 16)[:, h - 1]
legs = [i for i in range(16) if i % 4 != 3]
for lag in (0, 1):
    a, b = slice(lag, None), slice(0, len(X) - lag)
    print(f"lag {lag}: |jp - (q - def)| median {np.median(np.abs(jp[a][:, legs] - (q[b][:, legs] - DEF[legs]))):.4f}"
          f" | |jp - q| median {np.median(np.abs(jp[a][:, legs] - q[b][:, legs])):.4f}"
          f" | |jv*20 - dq| median {np.median(np.abs(jv[a] * 20 - dq[b])):.3f}"
          f" | |la - act| median {np.median(np.abs(la[a] - act[b])):.4f}")
print("rear knee q range", q[:, 10].min(), q[:, 10].max(), " jp newest range", jp[:, 10].min(), jp[:, 10].max())
