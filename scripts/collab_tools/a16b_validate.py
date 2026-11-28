"""Mars: validate arm 16b's batched wheel clearance inside the TRAINING simulator against MuJoCo's exact mj_geomDistance.
Builds the Arm16b env (256 envs), steps 150 policy steps with random leg actions (to sweep postures), then for every env
copies its leg joint angles into a CPU MjModel of the MJCF and compares side clearances. Prints error stats."""
import os

os.environ.setdefault("A15_START_LAUNCH", "3")
os.environ.setdefault("A15_START_UNEVEN", "1")
import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16b_env_cfg as b

cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16b")
cfg.scene.num_envs = 256
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env.reset()
torch.manual_seed(0)
n_act = env.action_manager.total_action_dim
errs, pairs = [], []
m = mujoco.MjModel.from_xml_path("xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
d = mujoco.MjData(m)
robot = env.scene["robot"]
names = robot.joint_names
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
gid = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, k) for k in b.WHEELS}
ft = np.zeros(6)
for step in range(150):
    env.step(torch.randn(env.num_envs, n_act, device=env.device) * 1.5)
    if step % 30 != 29:
        continue
    left, right = (x.cpu().numpy() for x in b.side_clearances(env))
    q = robot.data.joint_pos.cpu().numpy()
    for i in range(env.num_envs):
        d.qpos[:] = m.qpos0
        d.qpos[adr] = q[i]
        mujoco.mj_kinematics(m, d)
        el = mujoco.mj_geomDistance(m, d, gid["FL_wheel_collision"], gid["RL_wheel_collision"], 0.3, ft)
        er = mujoco.mj_geomDistance(m, d, gid["FR_wheel_collision"], gid["RR_wheel_collision"], 0.3, ft)
        for e, a, (A, B) in ((el, left[i], ("FL", "RL")), (er, right[i], ("FR", "RR"))):
            pairs.append((e, a))
            if e < 0.03:
                ca, cb = d.geom_xpos[gid[A + "_wheel_collision"]], d.geom_xpos[gid[B + "_wheel_collision"]]
                aa = d.geom_xmat[gid[A + "_wheel_collision"]].reshape(3, 3)[:, 2]
                ab = d.geom_xmat[gid[B + "_wheel_collision"]].reshape(3, 3)[:, 2]
                print(f"near {A}|{B} exact {e * 1000:+.1f} approx {a * 1000:+.1f} centre dist {np.linalg.norm(ca - cb) * 1000:.1f} "
                      f"c {np.round((ca - cb) * 1000, 1).tolist()} axis dot {aa @ ab:+.3f} q {np.round(q[i], 2).tolist()}")
pairs = np.array(pairs)
near = pairs[:, 0] < 0.03
print(f"samples {len(pairs)}, exact < 30 mm: {int(near.sum())}, exact min {pairs[:, 0].min() * 1000:+.1f} mm")
err = pairs[:, 1] - pairs[:, 0]
print(f"approx - exact (all): median {np.median(err) * 1000:+.2f} mm, p99 |err| {np.percentile(np.abs(err), 99) * 1000:.2f} mm")
if near.any():
    print(f"approx - exact (< 30 mm): max |err| {np.abs(err[near]).max() * 1000:.2f} mm, optimistic max {err[near].max() * 1000:+.2f} mm")
fp = (pairs[:, 1] < 0.005) & (pairs[:, 0] > 0.015)
act = pairs[:, 1] < 0.005
print(f"cost active (approx < 5 mm): {int(act.sum())} of {len(pairs)}; false alarms (exact > 15 mm): {int(fp.sum())}; "
      f"exact < 5 mm: {int((pairs[:, 0] < 0.005).sum())}")
if fp.any():
    print("false alarm rows (exact, approx) mm:", np.round(pairs[fp][:8] * 1000, 1).tolist())
