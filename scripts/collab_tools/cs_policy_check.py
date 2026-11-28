"""Does a CleanScratch policy see its command, and do its wheel outputs depend on it? Loads a JIT checkpoint, builds a
512-robot env, and (1) compares the command columns of the newest actor frame with the command term, (2) runs the
policy on the real observations and prints the mean wheel action for robots with a forward command vs standing, and
(3) feeds the SAME observations with the command columns overwritten by (0,0,0) / (1,0,0) / (2,0,0).
Usage (Mars): cs_policy_check.py <model_jit.pt>"""
import importlib
import sys
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
est = importlib.import_module("xterra_loco.mjlab.rl.estimator")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

cfg = cs.clean_scratch_env_cfg(play=False)
cfg.scene.num_envs = 512
cfg.scene.terrain.terrain_generator.num_rows = 3
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(sys.argv[1], map_location="cuda:0").eval()
obs, _ = env.reset()
act = torch.zeros(512, env.action_manager.total_action_dim, device="cuda:0")
tw = env.command_manager.get_term("twist")
tw.stand_until[:] = 0.0
for _ in range(100):
    obs, *_ = env.step(act)
    with torch.no_grad():
        act = pol(obs["actor"])
a = obs["actor"]
_, (cx, cw) = est.actor_layout(a.shape[1])
print("actor width", a.shape[1], "command columns", cx, cx + 1, cw)
print("obs cmd vs term cmd max abs diff:", float((a[:, cx:cx + 3] - tw.command).abs().max()))
W = list(est.WHEEL_ACTION_COLS)
fwd = tw.command[:, 0] > 0.5
still = tw.command.abs().sum(dim=1) < 0.05
with torch.no_grad():
    out = pol(a)
print("wheel action mean  forward-cmd %.3f  standing %.3f  (1 m/s needs about %.2f)" % (
    float(out[fwd][:, W].mean()), float(out[still][:, W].mean()), 1.0 / 0.086 / 5.0))
print("robot vx  forward-cmd %.3f" % float(env.scene["robot"].data.root_link_lin_vel_b[fwd, 0].mean()))
for c in (0.0, 1.0, 2.0):
    x = a.clone()
    x[:, cx:cx + 3] = torch.tensor([c, 0.0, 0.0], device="cuda:0")
    with torch.no_grad():
        o = pol(x)
    print("command (%.0f,0,0) in newest frame only -> wheel action mean %.3f, legs |a| %.3f" % (
        c, float(o[:, W].mean()), float(o[:, [i for i in range(16) if i not in W]].abs().mean())))
env.close()
