"""Stance geometry and body motion of a policy on xTerra's UNMODIFIED evaluator driver.

Wraps ``mujoco.mj_step`` (the driver file is not touched) and records, every 0.01 s:
time, body-frame forward/lateral speed, roll/pitch/yaw, body-frame roll/yaw rates,
the four wheel centres in the base frame (x, y, z) and the 12 leg joint angles.

    .venv/Scripts/python.exe -I scripts/leg_width_probe.py OUT.npy --model SCENE --policy CKPT \
        --cmd-vel 5 0 0 --duration 12
Columns: t, vx_b, vy_b, roll, pitch, yaw, wx_b, wz_b, x[FL FR RL RR], y[4], z[4], q[12 (leg-major hip/thigh/calf)]
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import mujoco  # noqa: E402

import sim2sim_mujoco_dhav1w as drv  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")
out = sys.argv[1]
rec: list = []
st: dict = {"n": 0}
_orig = mujoco.mj_step


def _step(m, d, *a, **k):
    _orig(m, d, *a, **k)
    st["n"] += 1
    if st["n"] % 20:  # evaluator dt 0.0005 s -> record at 100 Hz
        return
    if "base" not in st:
        st["base"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        st["w"] = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_wheel_collision") for l in LEGS]
        st["q"] = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{j}_joint")]
                   for l in LEGS for j in ("hip", "thigh", "calf")]
    b = st["base"]
    R = d.xmat[b].reshape(3, 3)
    p = d.xpos[b]
    w = np.array([R.T @ (d.geom_xpos[g] - p) for g in st["w"]])
    v = R.T @ d.qvel[:3]
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    rec.append([d.time, v[0], v[1], roll, pitch, yaw, d.qvel[3], d.qvel[5],
                *w[:, 0], *w[:, 1], *w[:, 2], *d.qpos[st["q"]]])


mujoco.mj_step = _step
sys.argv = ["sim2sim_mujoco_dhav1w.py", *sys.argv[2:]]
try:
    drv.main()
finally:
    np.save(out, np.array(rec))
