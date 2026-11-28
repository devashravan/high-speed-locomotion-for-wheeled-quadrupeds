"""Mars smoke test for arm 20a: the stance terms fire on unloaded fast flat sprints, stats fill. Usage: a20a_smoke.py <jit>"""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "3")
os.environ.setdefault("A15_START_UNEVEN", "1")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a

cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20a")
cfg.scene.num_envs = 1024
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(sys.argv[1], map_location="cuda:0").eval()
obs, _ = env.reset()
env._xt_a20a_t0 = int(env.common_step_counter) - 10 ** 6        # force stage 2 on, to see B and C fire too
rm = env.reward_manager
sums = {k: 0.0 for k in ("a20a_launch_height", "a20a_tuck", "a20a_thigh")}
with torch.no_grad():
    for k in range(250):
        obs, *_ = env.step(pol(obs["actor"]))
        for name in sums:
            sums[name] += float(rm.get_term_cfg(name).func(env).gt(0).float().sum())
m = a._fast_flat_unloaded(env)
print("fast flat unloaded envs now:", int(m.sum()), "of", env.num_envs)
print("env-steps with cost > 0 over 250 steps:", sums)
h, d, q = env._xt_a20a_hmin, env._xt_a20a_dmin, env._xt_a20a_dqmax
print("launch min height mean (set envs):", float(h[h < 5].mean()) if (h < 5).any() else None,
      "| min wheel dist:", float(d[d < 5].mean()) if (d < 5).any() else None,
      "| max front-thigh dev:", float(q[q > -5].mean()) if (q > -5).any() else None)
st = env._xt_a20a_stand
tw = env.command_manager.get_term("twist")
t = env.episode_length_buf.float() * env.step_dt
standing = (t < st)
print("sprint stand assigned:", int((st > 0).sum()), "| standing now:", int(standing.sum()),
      "| their cmd_vx max:", float(tw.vel_command_b[standing, 0].abs().max()) if standing.any() else None,
      "| their height mean:", float(env.scene["robot"].data.root_link_pos_w[standing, 2].mean()) if standing.any() else None)
