"""Print yaw held, drift and max roll over the last 5 s of one evaluator run. Usage: yaw_check_local.py <run dir>"""
import sys

import numpy as np

z = np.load(sys.argv[1] + "/timeseries.npz")
t = z["t"]
w = t > t[-1] - 5
i = np.searchsorted(t, t[-1] - 5)
print("yaw check: wz held %.2f, drift %.3f m, roll max %.1f deg"
      % (z["wz"][w].mean(), np.hypot(z["px"][-1] - z["px"][i], z["py"][-1] - z["py"][i]), np.degrees(abs(z["roll"][w])).max()))
