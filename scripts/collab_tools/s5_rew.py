"""Mars side (29 Nov, speed plan step 2): does the training reward pay for going faster in the sprint?
Rolls each policy in the Objective D2 training env (the env of the e6 / p1 / p2 runs, same reward weights via the
XT_D2_* variables, same seed) and keeps the robot-steps that are a steady straight sprint: forward command >= 5.5 for
at least 3 s, no side / yaw command, flat tile, no payload. No training.
Prints per policy: speed, total weighted reward per step, every reward term; then
 1. policy B minus policy A, term by term (A = first policy given);
 2. inside each policy: the fastest third of the robot-steps minus the slowest third, term by term (what the reward
    does when the SAME policy happens to be faster);
 3. by command bin: speed reached, speed error and the reward terms.
Usage (Mars ~/claude_stab): s5_rew.py <code root> <label>=<jit> [...]     XT_S5_ENVS=1024 XT_S5_STEPS=700"""
import os
import sys
import warnings

import torch

root = sys.argv[1]
POL = dict(a.split("=", 1) for a in sys.argv[2:])
sys.path.insert(0, root)
warnings.simplefilter("ignore")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm20g_env_cfg import _flat_tile, _loaded  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm21s_env_cfg import arm21d2_env_cfg  # noqa: E402

dev = "cuda:0" if torch.cuda.is_available() else "cpu"
ENVS, STEPS, SKIP = int(os.environ.get("XT_S5_ENVS", "1024")), int(os.environ.get("XT_S5_STEPS", "700")), 100
BINS = ((5.5, 6.2, "5.5-6.2"), (6.2, 6.8, "6.2-6.8"), (6.8, 9.9, ">= 6.8"))


def roll(jit):
    cfg = arm21d2_env_cfg(False)
    cfg.seed = 11
    cfg.scene.num_envs = ENVS
    torch.manual_seed(11)
    env = ManagerBasedRlEnv(cfg, device=dev)
    pol = torch.jit.load(jit, map_location=dev).eval()
    obs, _ = env.reset()
    names = list(env.reward_manager.active_terms)
    streak = torch.zeros(ENVS, device=dev)
    rows, share = [], []
    for step in range(STEPS):
        with torch.no_grad():
            act = pol(obs["actor"])
        c = env.command_manager.get_command("twist").clone()
        obs, *_ = env.step(act)
        streak = torch.where(c[:, 0] >= 5.5, streak + 1.0, torch.zeros_like(streak))
        streak = torch.where(env.episode_length_buf <= 1, torch.zeros_like(streak), streak)
        if step < SKIP:
            continue
        m = (streak >= 150) & (c[:, 1].abs() < 0.05) & (c[:, 2].abs() < 0.1) & _flat_tile(env) & ~_loaded(env)
        share.append(float(m.float().mean()))
        if bool(m.any()):
            r = env.reward_manager._step_reward[m]
            v = env.scene["robot"].data.root_link_lin_vel_b[m, 0]
            rows.append(torch.cat([c[m, 0:1], v[:, None], r], dim=1).cpu())
    env.close()
    return names, torch.cat(rows), sum(share) / max(len(share), 1)


def line(names, d, k=9, thr=1e-4):
    order = torch.argsort(d.abs(), descending=True)[:k]
    return "  ".join(f"{names[i]} {float(d[i]):+.4f}" for i in order.tolist() if abs(float(d[i])) >= thr)


res = {}
for lab, jit in POL.items():
    names, x, sh = roll(jit)
    res[lab] = (names, x)
    c, v, r = x[:, 0], x[:, 1], x[:, 2:]
    print(f"== {lab}: {len(x)} steady sprint robot-steps ({100 * sh:.1f} % of the batch), command mean {float(c.mean()):.2f}, "
          f"speed mean {float(v.mean()):.3f} (10 / 50 / 90 %: {float(v.quantile(0.1)):.2f} / {float(v.quantile(0.5)):.2f} / "
          f"{float(v.quantile(0.9)):.2f}), total reward per step {float(r.sum(dim=1).mean()):+.4f}")
    print("   every term, mean per step: " + "  ".join(f"{n} {float(m):+.4f}" for n, m in zip(names, r.mean(dim=0)) if abs(float(m)) >= 1e-4))
    lo, hi = v <= v.quantile(1 / 3), v >= v.quantile(2 / 3)
    d = r[hi].mean(dim=0) - r[lo].mean(dim=0)
    print(f"   fastest third ({float(v[hi].mean()):.2f} m/s) minus slowest third ({float(v[lo].mean()):.2f} m/s): total {float(d.sum()):+.4f}   " + line(names, d))
    for a, b, nm in BINS:
        m = (c >= a) & (c < b)
        if int(m.sum()) < 300:
            continue
        print(f"   command {nm:8s}: {int(m.sum()):6d} steps, speed {float(v[m].mean()):.3f}, short by {float((c[m] - v[m]).mean()):.2f}, "
              f"total {float(r[m].sum(dim=1).mean()):+.4f}   " + line(names, r[m].mean(dim=0), 7))
labs = list(res)
na, xa = res[labs[0]]
for lab in labs[1:]:
    nb, xb = res[lab]
    assert na == nb
    d = xb[:, 2:].mean(dim=0) - xa[:, 2:].mean(dim=0)
    print(f"== {lab} minus {labs[0]}: speed {float(xb[:, 1].mean() - xa[:, 1].mean()):+.3f} m/s, total reward per step {float(d.sum()):+.4f}   " + line(na, d, 12))
print("S5_DONE")
