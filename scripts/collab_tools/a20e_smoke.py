"""Arm 20e live check (no training): roll a policy in the Arm20e training env and verify the onset clock and masks.
Prints, over the rollout: launch / cruise mask fractions, whether the sprint anchor ever fires inside the launch window
(must be 0), launch pitch (deg, + = nose down) mean and p95 among launch steps, dip cost when active, and a few stand
episodes' (stand, since) pairs right after their command. Usage: a20e_smoke.py <policy jit> [num_envs=1024] [steps=300]"""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "3")
os.environ.setdefault("A15_START_UNEVEN", "1")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e

policy = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 300
torch.manual_seed(0)
cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20e")
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(policy, map_location="cuda:0").eval()
obs, _ = env.reset()
L = C = A = overlap = tot = 0
pitches, dips, stand_pairs = [], [], []
with torch.no_grad():
    for i in range(steps):
        obs, *_ = env.step(pol(obs["actor"]))
        launch, cruise, _ = e._windows(env)
        anchor = env.extras["anchor_mask"]
        L += int(launch.sum()); C += int(cruise.sum()); A += int(anchor.sum()); tot += env.num_envs
        overlap += int((anchor & launch).sum())
        if launch.any():
            pitches.append(torch.rad2deg(e._pitch(env)[launch]).cpu())
            dips.append(e.dip_cost(e._pitch(env)[launch]).cpu())
        s = e._since(env)
        stand = env._xt_a20a_stand
        just = (stand > 0) & (s >= 0) & (s < env.step_dt) & e._fast_flat_unloaded(env)
        for j in just.nonzero().flatten()[:2].tolist():
            if len(stand_pairs) < 6:
                stand_pairs.append((round(float(stand[j]), 2), round(float(s[j]), 3),
                                    round(float(env.command_manager.get_term("twist").dash_time[j]), 2)))
p = torch.cat(pitches) if pitches else torch.zeros(1)
d = torch.cat(dips) if dips else torch.zeros(1)
print(f"SMOKE steps {steps} envs {n}: launch frac {L / tot:.4f} cruise frac {C / tot:.4f} anchor frac {A / tot:.4f}")
print(f"SMOKE anchor inside launch window: {overlap} (must be 0)")
print(f"SMOKE launch pitch deg mean {float(p.mean()):+.2f} p95 {float(p.quantile(0.95)):+.2f} max {float(p.max()):+.2f}; "
      f"dip cost mean {float(d.mean()):.3f}, frac > 0 {float((d > 0).float().mean()):.3f}")
print(f"SMOKE stand episodes at command onset (stand s, since s, dash_time s): {stand_pairs}")
env.close()
