"""Top-view wheel traces for a turn in place (26 Nov, ChatGPT Round 92 request): (0, 0, wz) for 2 full rotations
(+2 s settle), judge-style evaluator, measured law, obs-noise 1, seed 0. Per policy one panel: world x-y path of each
wheel centre (full forward kinematics of the logged base pose + joints), solid dots where the wheel is on the ground,
faint line where it is lifted (> r + 15 mm), trunk path in black. Usage (Mars):
yaw_topview.py <out_dir> <png> <wz> <label>=<jit> [...]"""
import os
import subprocess
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from yaw_gate import PY, R_WHEEL, RITH, wheel_tracks  # noqa: E402

OUT, PNG, WZ = os.path.abspath(sys.argv[1]), sys.argv[2], float(sys.argv[3])
POL = dict(a.split("=", 1) for a in sys.argv[4:])
DUR = 2.0 + 2 * 2 * np.pi / abs(WZ)
COL = ("tab:blue", "tab:orange", "tab:green", "tab:red")
os.makedirs(OUT, exist_ok=True)
fig, axs = plt.subplots(1, len(POL), figsize=(5 * len(POL), 5), squeeze=False)
for k, (lab, pol) in enumerate(POL.items()):
    out = os.path.join(OUT, f"{lab}_wz{WZ:+.1f}")
    if not os.path.exists(os.path.join(out, "timeseries.npz")):
        a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "top", "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--noise-seed", "0", "--obs-noise", "1", "--cmd-vel", "0", "0", str(WZ),
             "--duration", f"{DUR:.1f}", "--out", out]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(a, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    z = np.load(os.path.join(out, "timeseries.npz"))
    idx = np.nonzero(z["t"] >= 2.0)[0]
    pos, _ = wheel_tracks(z, idx)
    ax = axs[0, k]
    for j, name in enumerate(("FL", "FR", "RL", "RR")):
        up = pos[:, j, 2] - R_WHEEL > 0.015
        ax.plot(pos[:, j, 0], pos[:, j, 1], color=COL[j], lw=0.5, alpha=0.35)
        ax.scatter(pos[~up, j, 0], pos[~up, j, 1], s=2, color=COL[j], label=f"{name} on ground")
    ax.plot(z["px"][idx], z["py"][idx], "k-", lw=1.5, label="trunk")
    ax.set_aspect("equal")
    ax.set_title(f"{lab}  wz {WZ:+.1f}  yaw held {z['wz'][idx].mean():+.2f}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(PNG, dpi=110)
print("saved", PNG)
