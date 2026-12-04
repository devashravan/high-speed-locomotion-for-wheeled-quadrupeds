"""Print the 16 joint positions at the first self-contact physics step of a sub.npz and at a clear time.
Usage: python pose_from_sub.py <run dir> <clear time s>"""
import os, sys
import numpy as np
s = np.load(os.path.join(sys.argv[1], "sub.npz"))
i = int(np.argmax(s["sc"] > 0))
j = int(np.argmin(np.abs(s["t"] - float(sys.argv[2]))))
print("contact", i, round(float(s["t"][i]), 4), ",".join(f"{v:.4f}" for v in s["q"][i]))
print("clear  ", j, round(float(s["t"][j]), 4), ",".join(f"{v:.4f}" for v in s["q"][j]))
