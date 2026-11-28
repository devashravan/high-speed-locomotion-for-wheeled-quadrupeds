"""Mars smoke test for arm 20: does the support latch fire on loaded pothole drops (and rarely on ordinary swing)?
Rolls a policy in the Arm20 env (uneven cohort at full depth L3) and reports latch events, cohort-rough steps, the
commanded-vs-reach gap while latched, and how many latched envs then fell. Usage: a20_smoke.py <jit>"""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "3")
os.environ.setdefault("A15_START_UNEVEN", "3")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401

cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20")
cfg.scene.num_envs = 1024
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(sys.argv[1], map_location="cuda:0").eval()
obs, _ = env.reset()
rm = env.reward_manager
events, latched_steps, rough_steps, flat_dash_latched = 0, 0, 0, 0
prev = None
ever = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
fell_after = 0
with torch.no_grad():
    for k in range(700):
        obs, _, term, _, _ = env.step(pol(obs["actor"]))
        leg = env._xt_a20_leg
        on = leg >= 0
        if prev is not None:
            events += int((on & ~prev).sum())
        prev = on.clone()
        ever |= on
        latched_steps += int(on.sum())
        unev = env._xt_a15_uneven
        x = env.scene["robot"].data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
        rough_steps += int((unev & (x >= 20)).sum())
        tm = env.termination_manager
        fell = tm.get_term("fell_over") | tm.get_term("base_contact")
        fell_after += int((fell & ever).sum())
        ever &= ~term.bool() if term.dtype == torch.bool else ~(term > 0)
print(f"latch events {events}, latched env-steps {latched_steps}, cohort rough env-steps {rough_steps} "
      f"({latched_steps / max(rough_steps, 1):.3%} of rough steps latched); falls of envs that had latched {fell_after}")
acc = env._xt_a20_acc
print("acc (rough steps, latched, cost sum, gap sum):", [round(float(v), 2) for v in acc])
