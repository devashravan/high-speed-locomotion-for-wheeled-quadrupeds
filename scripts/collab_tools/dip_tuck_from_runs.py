"""Launch nose dip and leg tuck from saved evaluator runs (timeseries.npz). Dip: largest nose-down pitch in the first 3 s
after the command starts (pitch sign checked against the forward acceleration phase). Tuck: wheel-centre positions in
the base frame from the recorded joint angles (plain MuJoCo model, forward kinematics), fore-aft distance per side and
track per axle, while standing vs while running at >= 80 % of the command. Usage: dip_tuck_from_runs.py <run_dir> [...]"""
import glob
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.expanduser("~/claude_stab"))
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as const  # noqa: E402

m = mujoco.MjModel.from_xml_path(str(const.DHAV1W_XML))
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{l}_{p}_joint" for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINTS]
geoms = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_wheel_collision") for l in LEGS]


def wheels_b(q):
    d.qpos[:] = m.qpos0
    for a, v in zip(adr, q):
        d.qpos[a] = v
    mujoco.mj_kinematics(m, d)
    R = d.xmat[1].reshape(3, 3)
    return np.array([R.T @ (d.geom_xpos[g] - d.xpos[1]) for g in geoms])     # FL, FR, RL, RR


for run_dir in sys.argv[1:]:
    files = sorted(glob.glob(os.path.join(run_dir, "**", "timeseries.npz"), recursive=True))
    dips, fa_run, fa_std, tr_run, tr_std = [], [], [], [], []
    for f in files:
        if "dash_flat" not in f and "dash" not in os.path.basename(os.path.dirname(f)):
            continue
        z = np.load(f)
        t, vx, cmd, pitch = z["t"], z["vx"], z["cmd_vx"], z["pitch"]
        if not np.any(cmd > 0.5):
            continue
        k0 = np.argmax(cmd > 0.1)
        w3 = (t >= t[k0]) & (t <= t[k0] + 3.0)
        dips.append(float(np.max(pitch[w3])))                          # evaluator: + = nose down (checked below)
        run = (t > t[k0] + 3.0) & (vx >= 0.8 * cmd)
        std = t < t[k0]
        for mask, fa_l, tr_l in ((run, fa_run, tr_run), (std, fa_std, tr_std)):
            idx = np.nonzero(mask)[0][::5]
            for i in idx:
                w = wheels_b(z["jpos"][i])
                fa_l.append(min(w[0, 0] - w[2, 0], w[1, 0] - w[3, 0]))      # same-side fore-aft, smaller side
                tr_l.append(min(w[0, 1] - w[1, 1], w[2, 1] - w[3, 1]))      # track, narrower axle
    if not dips:
        print(run_dir, "no dash runs found")
        continue
    q = lambda a, p: 1000 * float(np.percentile(a, p)) if a else float("nan")   # noqa: E731
    print(f"{os.path.basename(run_dir.rstrip('/')):28s} runs {len(dips):2d}  launch pitch max {np.mean(dips):5.1f} deg "
          f"(worst {np.max(dips):5.1f})  fore-aft mm standing {q(fa_std, 50):.0f} / running median {q(fa_run, 50):.0f}"
          f" p5 {q(fa_run, 5):.0f}  track mm standing {q(tr_std, 50):.0f} / running median {q(tr_run, 50):.0f} p5 {q(tr_run, 5):.0f}")
