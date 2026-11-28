"""CleanScratch-1: does the ZERO action (the standing imitation target) stand stably with the payload?
Jumps the curriculum to stage 4 (15 % loaded: exact 10 kg corners and 5-10 kg anywhere in the envelope), holds every
robot at zero command and zero action for 4 s without pushes, and reports height, tilt and falls for unloaded robots,
exact corner cases and the other loaded robots. Usage: cs_payload_stand_check.py"""
import importlib
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

N = 2048
cfg = cs.clean_scratch_env_cfg(play=False)
cfg.seed = 11
cfg.scene.num_envs = N
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
st = cs.cs_state(env)
for k in cs.CLASSES:
    st["exams"][k]["cap"] = 6.0
env.reset()
env.reset()                                                              # the second reset applies stage 4 to the events
env.event_manager.get_term_cfg("push_force").params["force_magnitude"] = (0.0, 0.0)
tw = env.command_manager.get_term("twist")
tw.stand_until[:] = 100.0                                                # everybody holds a zero command
tw.is_standing_env[:] = True
robot = env.scene["robot"]
act = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)
fell = torch.zeros(N, dtype=torch.bool, device=env.device)
loaded0 = cs.loaded(env).clone()
case0 = env._xt_full_case.clone()
flat0 = env.scene.terrain.terrain_types == tw.flat_col
zmin = torch.full((N,), 9.0, device=env.device)
why = {k: torch.zeros(N, dtype=torch.bool, device=env.device) for k in ("base_contact", "fell_over", "cs_self_contact", "bad_root_state")}
fall_t = torch.zeros(N, device=env.device)
tilt_max = torch.zeros(N, device=env.device)
for step in range(200):
    env.step(act)
    new = env.termination_manager.terminated & ~fell
    for name in ("base_contact", "fell_over", "cs_self_contact", "bad_root_state"):
        why[name] |= new & env.termination_manager.get_term(name)
    fall_t = torch.where(new, torch.full_like(fall_t, step * env.step_dt), fall_t)
    fell |= env.termination_manager.terminated
    alive = ~fell
    z = robot.data.root_link_pos_w[:, 2]
    tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)))
    zmin = torch.where(alive, torch.minimum(zmin, z), zmin)
    tilt_max = torch.where(alive, torch.maximum(tilt_max, tilt), tilt_max)
print("emitted command max |c| during the hold: %.4f" % float(tw.command.abs().max()))
print("severity of the uniform loads in this batch: %.2f" % float(env._cs_sev_uniform))


def report(tag, sel):
    sel = sel & flat0
    n = int(sel.sum())
    if n == 0:
        print(f"{tag:34s} none")
        return
    ok = sel & ~fell
    f = sel & fell
    reasons = {k: int((v & f).sum()) for k, v in why.items() if int((v & f).sum())}
    if int(ok.sum()) == 0:
        print(f"{tag:34s} n={n:4d} fell={int(f.sum()):3d} ALL FELL, reasons {reasons}, mean time {float(fall_t[f].mean()):.2f} s")
        return
    data = robot.data
    v = data.root_link_lin_vel_b[ok, :2].norm(dim=1)
    print(f"{tag:34s} n={n:4d} fell={int((sel & fell).sum()):3d} z_end={float(data.root_link_pos_w[ok, 2].mean()):.4f} "
          f"z_min={float(zmin[ok].min()):.4f} tilt_end={float(tilt_max[ok].mean()):.2f} tilt_max={float(tilt_max[ok].max()):.2f} deg "
          f"speed_end={float(v.mean()):.4f} max={float(v.max()):.4f} m/s reasons={reasons}"
          + (f" fall_t={float(fall_t[f].mean()):.2f}s" if int(f.sum()) else ""))


report("unloaded (flat)", ~loaded0)
report("loaded, exact 10 kg corner (flat)", loaded0 & (case0 >= 0))
report("loaded, envelope (flat)", loaded0 & (case0 < 0))
for c in range(int(case0.max()) + 1):
    report(f"  exact case {c}", loaded0 & (case0 == c))
env.close()
