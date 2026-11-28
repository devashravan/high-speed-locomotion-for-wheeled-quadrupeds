"""Arm 20g live check (no training): roll a policy in the Arm20g env; print the training-side wheel spacing on flat fast
unloaded locomotion (base-frame fore-aft 0.3 s mean, track front / rear, 3-D same-side minimum) to compare with the
evaluator (wheel_spacing.py: fore-aft median 537, track 319 / 275 for 20d @370), the per-term cost when active, and the
anchor2 mask fraction (obstacle / payload, standing excluded). Usage: a20g_smoke.py <policy jit> [num_envs=1024] [steps=300]"""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "3")
os.environ.setdefault("A15_START_UNEVEN", "1")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20g_env_cfg as g

pol_p = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 300
cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20g")
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(pol_p, map_location="cuda:0").eval()
obs, _ = env.reset()
tf, tr, fa, d3, a2 = [], [], [], [], 0
rm = env.reward_manager
names = list(rm.active_terms)
keys = [k for k in names if k.startswith('a20g_')]
rs = {k: [0.0, 0, 0] for k in keys}
with torch.no_grad():
    for i in range(steps):
        obs, *_ = env.step(pol(obs["actor"]))
        fast = g._locomoting(env) & g._flat_tile(env) & ~g._loaded(env) & (env.command_manager.get_term("twist").command[:, 0] > 5.0)
        pos, (fa_i, tr_i) = g._spacing(env)
        if fast.any():
            tf.append(tr_i[fast, 0].cpu()); tr.append(tr_i[fast, 1].cpu()); fa.append(fa_i[fast].mean(dim=1).cpu())
            d = torch.stack(((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1)), dim=1).min(dim=1).values
            d3.append(d[fast].cpu())
        a2 += int(env.extras["anchor2_mask"].sum())
        loco = g._locomoting(env)
        for k in keys:
            v = rm._step_reward[:, names.index(k)]
            rs[k][0] += float(v[loco].sum()); rs[k][1] += int(loco.sum()); rs[k][2] += int((v[loco] != 0).sum())
q = lambda x: torch.cat(x) if x else torch.zeros(1)
f, r, a, m3 = q(tf), q(tr), q(fa), q(d3)
print(f"SMOKE flat fast loco samples {len(f)}: track front median {1000 * f.median():.0f} rear {1000 * r.median():.0f} mm; "
      f"fore-aft (inst, mean of sides) median {1000 * a.median():.0f} p5 {1000 * a.quantile(0.05):.0f} mm; "
      f"3-D same-side min p5 {1000 * m3.quantile(0.05):.0f} min {1000 * m3.min():.0f} mm")
print(f"SMOKE anchor2 frac {a2 / (steps * n):.3f}; cost when active: " + ", ".join(
    f"{k} {float(v[2] / max(v[1], 1)):.3f} (on {float(v[1] / max(v[0], 1)):.2f})"
    for k, v in getattr(env, "_xt_a20a_acc", {}).items() if k in ("fa", "gmin", "track")))
print("SMOKE reward per locomoting step (weighted, x dt):", {k: (round(v[0] / max(v[1], 1), 4), f'nonzero {v[2] / max(v[1], 1):.2f}') for k, v in rs.items()})
print("SMOKE stats", {k: round(v, 1) for k, v in g._a20g_stats(env, torch.arange(n, device=env.device)).items()})
env.close()
