"""Arm21 live check (no training): roll a policy in an Arm21 task and print the a21 exposure stats and the per-step value of
each a21 reward term, to catch runtime errors before a launch. Usage: a21_smoke.py <task suffix e.g. Arm21F> <policy jit>
[num_envs=512] [steps=400]"""
import sys

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm21_env_cfg as a21

task, pol_p = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 512
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 400
cfg = load_env_cfg(f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{task}")
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(pol_p, map_location="cuda:0").eval()
obs, _ = env.reset()
rm = env.reward_manager
names = list(rm.active_terms)
keys = [k for k in names if k.startswith("a21_")]
acc = {k: [0.0, 0] for k in keys}
sums = {}
with torch.no_grad():
    for i in range(steps):
        obs, *_ = env.step(pol(obs["actor"]))
        for k in keys:
            v = rm._step_reward[:, names.index(k)]
            acc[k][0] += float(v.sum())
            acc[k][1] += int((v != 0).sum())
        for key, a in getattr(env, "_xt_a21_sum", {}).items():
            s = sums.setdefault(key, torch.zeros(2))
            s += a.cpu()
            a.zero_()
print("SMOKE terms (sum of weighted x dt over all env steps, nonzero count):", {k: (round(v[0], 3), v[1]) for k, v in acc.items()})
print("SMOKE stats", {k: (round(float(v[1] / v[0]), 4) if v[0] > 0 else None, int(v[0])) for k, v in sums.items()})
env.close()
