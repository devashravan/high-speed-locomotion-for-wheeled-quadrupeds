"""CleanScratch-1: what the ZERO action (default joint targets) really gives on flat ground, standing and rolling at
1 m/s with the wheels only: trunk height, per-joint offset from the default, wheel fore-aft / track / 3-D same-side gap,
and the spacing / posture costs. Usage: cs_pose_check.py"""
import importlib
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
a20 = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm20a_env_cfg")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

N = 256
cfg = cs.clean_scratch_env_cfg(play=False)
cfg.seed = 5
cfg.scene.num_envs = N
from mjlab.managers import TerminationTermCfg  # noqa: E402

GROUPS = cs.PEN_GROUPS


def dbg(env):
    acc = getattr(env, "_dbg", None)
    if acc is None:
        acc = env._dbg = torch.zeros(env.num_envs, len(GROUPS), device=env.device)
    for k, name in enumerate(GROUPS):
        acc[:, k] += env.scene[name].touched.float().view(env.num_envs, -1).amax(dim=1)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


cfg.terminations["dbg"] = TerminationTermCfg(func=dbg)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
env.reset()
tw = env.command_manager.get_term("twist")
robot = env.scene["robot"]
ids = cs._leg_ids(env)
act = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)


def report(tag, sel):
    data = robot.data
    dq = (data.joint_pos[:, ids] - data.default_joint_pos[:, ids])[sel]
    pos, (fa, tr) = cs._spacing(env)
    d3 = torch.stack(((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1)), dim=1)[sel]
    print(f"\n== {tag}: {int(sel.sum())} robots")
    print("  trunk z %.4f | vx %.3f | pitch %.2f deg" % (
        float(data.root_link_pos_w[sel, 2].mean()), float(data.root_link_lin_vel_b[sel, 0].mean()),
        float(torch.rad2deg(torch.asin(data.projected_gravity_b[sel, 0])).mean())))
    print("  dq mean per joint [rad]:", " ".join(f"{n.replace('_joint', '')}={v:+.3f}" for n, v in zip(a20.LEG_JOINTS, dq.mean(0).tolist())))
    print("  |dq| L2 %.3f | default q:" % float(dq.norm(dim=1).mean()),
          " ".join(f"{v:+.2f}" for v in data.default_joint_pos[0, ids].tolist()))
    print("  fore-aft L/R %.4f %.4f | track F/R %.4f %.4f | 3-D gap L/R %.4f %.4f" % (
        *fa[sel].mean(0).tolist(), *tr[sel].mean(0).tolist(), *d3.mean(0).tolist()))
    print("  costs: fa %.3f track %.3f joint_pos(raw) %.3f stand_pose %.3f stand_height %.3f" % (
        float(cs.fa_cost(fa[sel]).mean()), float(cs.track_cost(tr[sel]).mean()), float(dq.norm(dim=1).mean()),
        float(cs.stand_pose_cost(dq).mean()), float(cs.stand_height_cost(data.root_link_pos_w[sel, 2], cs.STAND_H).mean())))


flat0 = env.scene.terrain.terrain_types == tw.flat_col
for _ in range(100):                                                     # 2 s at zero action
    env.step(act)
alive = env.episode_length_buf >= 100
report("flat, zero action, zero command (standing 2 s)", flat0 & alive & cs.standing(env))
report("flat, zero action, commanded but legs and wheels at zero", flat0 & alive & ~cs.standing(env))
print("  contact steps per robot over the 2 s stand, by group:", dict(zip(GROUPS, [round(float(v), 3) for v in env._dbg[flat0 & alive].mean(0).tolist()])))
env._dbg.zero_()
for _ in range(150):                                                     # 3 s rolling at the command with the wheels only
    cmd = tw.command
    act.zero_()
    for j in (3, 7, 11, 15):
        act[:, j] = cmd[:, 0] / 0.086 / 5.0
    env.step(act)
alive = env.episode_length_buf >= 250
sel = flat0 & alive & tw.is_dash_env & (tw.since_onset > 2.0) & (tw.tile_class() == 0)
report("flat dash, wheels-only at the command, >= 2 s after launch", sel)
print("  commanded vx %.3f" % float(tw.command[sel, 0].mean()))
print("  contact steps per robot over the 3 s roll, by group:", dict(zip(GROUPS, [round(float(v), 3) for v in env._dbg[sel].mean(0).tolist()])))
print("  share of these robots with any forbidden contact: %.3f" % float((env._dbg[sel].sum(1) > 0).float().mean()))
hz = alive & tw.is_dash_env & (env.scene.terrain.terrain_types != tw.flat_col)
print("  hazard-column dashes (row 0): contact steps by group:", dict(zip(GROUPS, [round(float(v), 3) for v in env._dbg[hz].mean(0).tolist()])), "any: %.3f" % float((env._dbg[hz].sum(1) > 0).float().mean()))
names = list(env.reward_manager.active_terms)
r = env.reward_manager._step_reward[sel].mean(0)
print("  reward terms (weighted, per second):", {n: round(float(r[i]), 3) for i, n in enumerate(names) if abs(float(r[i])) > 0.02})
print("  wheel joint vel [rad/s]:", [round(float(v), 2) for v in robot.data.joint_vel[sel][:, robot.find_joints(['FL_wheel_joint', 'RL_wheel_joint', 'FR_wheel_joint', 'RR_wheel_joint'], preserve_order=True)[0]].mean(0).tolist()])
env.close()
