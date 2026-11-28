"""Debug a teacher run: action / joint ranges over the last 1.2 s. Usage: st_debug.py <run dir> [<run dir> ...]"""
import sys

import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=200)
for d in sys.argv[1:]:
    z = np.load(f"{d}/timeseries.npz")
    t = z["t"]
    w = t > t[-1] - 1.2
    a, q = z["actions"][w], z["jpos"][w]
    print(d, "t", t[0], t[-1], "cmd_wz", z["cmd_wz"][-1], "height", z["height"][w].mean())
    for n, leg in enumerate(("FL", "FR", "RL", "RR")):
        print(f"  {leg} action min {a[:, 4 * n:4 * n + 4].min(0)} max {a[:, 4 * n:4 * n + 4].max(0)} | "
              f"jpos min {q[:, 4 * n:4 * n + 3].min(0)} max {q[:, 4 * n:4 * n + 3].max(0)}")
    print("  leg_sat", z["leg_sat"][w].mean(), "target_clipped", z["target_clipped"][w].mean())
