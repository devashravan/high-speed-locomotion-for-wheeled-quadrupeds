"""Launch close-up (arm 20f): every 0.2 s for the first 2 s after command onset: vx, pitch (deg, + = nose down), mean front
thigh deviation, the four raw wheel actions (FL FR RL RR) and the FL wheel speed. Usage: launch_wheels.py <case dir> [...]"""
import sys

import numpy as np

DEFAULT_FT = np.array([0.65, 0.65])
for c in sys.argv[1:]:
    z = np.load(c + "/timeseries.npz")
    i0 = int(np.argmax(z["cmd_vx"] > 0.1))
    a, q = z["actions"], z["jpos"]
    print("==", c)
    print("    t     vx  pitch  Fthigh   wheel actions FL    FR    RL    RR   FL wheel rad/s")
    for k in range(0, 101, 10):
        i = min(i0 + k, len(q) - 1)
        acts = " ".join(f"{a[i, j]:+5.1f}" for j in (3, 7, 11, 15))
        print(f"  {k * 0.02:4.2f}  {z['vx'][i]:5.2f}  {np.degrees(z['pitch'][i]):+5.1f}  "
              f"{(q[i, [1, 5]] - DEFAULT_FT).mean():+.2f}   {acts}   {z['jvel'][i, 3]:+6.1f}")
