"""Leg stroke comparison (dash window, policy rate timeseries): per leg pair, thigh angle p1 / p99 (front thigh swing-back
extreme = max), rear thigh min (swing-forward extreme), calf p1, stride frequency estimate (zero crossings of the front-left
thigh velocity), and the gap distribution from sub.npz if present. Usage: python stride_cmp.py <run dir> [...]"""
import glob, os, sys
import numpy as np
for d in sys.argv[1:]:
    z = np.load(os.path.join(d, "timeseries.npz"))
    k0 = int(np.argmax(z["cmd_vx"] > 0.1))
    t, q, dq = z["t"][k0:], z["jpos"][k0:], z["jvel"][k0:]
    cruise = t > t[0] + 6.0
    q, dq, tt = q[cruise], dq[cruise], t[cruise]
    f = lambda c: f"{np.percentile(q[:, c], 1):+.2f}..{np.percentile(q[:, c], 99):+.2f}"
    s = np.sign(dq[:, 1]); zc = np.sum(np.abs(np.diff(s)) > 0) / 2.0 / max(tt[-1] - tt[0], 1e-6)
    print(f"{d:40s} FLthigh {f(1)} FRthigh {f(5)} RLthigh {f(9)} RRthigh {f(13)} | RLcalf {f(10)} | stride {zc:.2f} Hz")
