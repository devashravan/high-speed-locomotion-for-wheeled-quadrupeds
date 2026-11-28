"""ChatGPT's yaw / lateral diagnostics (Round 54) on one checkpoint, training env, flat-column robots, 8 s per case.
A. Policy (mean action) on fixed commands: achieved wz / vy, reward attribution against a zero command, and the
   policy's left / right wheel RESIDUALS (action minus the feed-forward).
B. Scripted, legs at zero action: pure yaw 0.8 rad/s with the feed-forward differential x 0, 1, 2, 3.
C. Command occupancy in normal training: share of steps with a yaw-exam command, a fast-turn command, a lateral one.
Usage (Mars): cs_yaw_probe.py <model_jit.pt> [num_envs=1024]"""
import importlib
import sys
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
est = importlib.import_module("xterra_loco.mjlab.rl.estimator")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

N = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
cfg = cs.clean_scratch_env_cfg(play=False)
cfg.seed = 13
cfg.scene.num_envs = N
cfg.scene.terrain.terrain_generator.num_rows = 3
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(sys.argv[1], map_location="cuda:0").eval()
tw = env.command_manager.get_term("twist")
names = list(env.reward_manager.active_terms)
W, SIDE = list(est.WHEEL_ACTION_COLS), torch.tensor(est.WHEEL_SIDE, device="cuda:0")
HT, RAD, SC = 0.1976, 0.086, 5.0
dev = "cuda:0"

# ---- C first: occupancy under the normal command generator
obs, _ = env.reset()
occ = torch.zeros(4, device=dev)
st = cs.cs_state(env)
with torch.no_grad():
    for k in range(600):
        obs, *_ = env.step(pol(obs["actor"]))
        c = tw.command
        lim = cs.yaw_limit(st["yaw"]["cap"], st["turn"]["a_lat"], c[:, 0])
        occ += torch.stack(((c[:, 2].abs() >= 0.3).float().mean(),
                            ((c[:, 0].abs() < 1.0) & (c[:, 2].abs() >= 0.75 * st["yaw"]["cap"])).float().mean(),
                            ((c[:, 2].abs() >= 0.75 * lim) & (c[:, 2].abs() >= 0.3)).float().mean(),
                            (c[:, 1].abs() >= 0.2).float().mean()))
occ /= 600
print("C. occupancy: |wz| >= 0.3: %.1f %%; yaw-exam band: %.1f %%; near the yaw limit: %.1f %%; |vy| >= 0.2: %.1f %%"
      % tuple((100 * occ).tolist()))
cs.cs_state(env)["peak"] = 1.0


def run(cmd, policy=True, diff_gain=None, steps=400, skip=100):
    obs, _ = env.reset()
    tw.stand_until[:] = 0.0
    tw.hold[:] = False
    tw.is_standing_env[:] = False
    tw.is_heading_env[:] = False
    tw.is_dash_env[:] = False
    flat = env.scene.terrain.terrain_types == tw.flat_col
    c = torch.tensor(cmd, device=dev)
    tot = torch.zeros(len(names), device=dev)
    n = wz = vy = vx = 0.0
    res = torch.zeros(2, device=dev)
    act = torch.zeros(N, env.action_manager.total_action_dim, device=dev)
    with torch.no_grad():
        for k in range(steps):
            tw.request[:] = c
            if policy:
                act = pol(obs["actor"])
            else:
                act.zero_()
                v = (c[0] + SIDE * HT * c[2] * diff_gain) / RAD / SC
                act[:, W] = v
            obs, *_ = env.step(act)
            if k >= skip:
                m = flat & (env.episode_length_buf > skip)
                if not m.any():
                    continue
                d = env.scene["robot"].data
                tot += env.reward_manager._step_reward[m].sum(0)
                n += float(m.sum())
                wz += float(d.root_link_ang_vel_b[m, 2].sum())
                vy += float(d.root_link_lin_vel_b[m, 1].sum())
                vx += float(d.root_link_lin_vel_b[m, 0].sum())
                cm = tw.command[m]
                ff = (cm[:, 0:1] + SIDE * HT * cm[:, 2:3]) / RAD / SC
                r = act[m][:, W] - ff
                res += torch.stack((r[:, [0, 2]].mean(1).sum(), r[:, [1, 3]].mean(1).sum()))
    n = max(n, 1.0)
    return {"wz": wz / n, "vy": vy / n, "vx": vx / n, "per": tot / n, "res": (res / n).tolist()}


base = run((0.0, 0.0, 0.0))
print("A. policy, mean action. Reward differences are against a zero command (+ = the command pays more).")
for cmd in ((0, 0, 0.2), (0, 0, -0.2), (0, 0, 0.4), (0, 0, -0.4), (0, 0, 0.8), (0, 0, -0.8), (0, 0, 1.0), (0, 0, -1.0),
            (0.5, 0, 0.5), (0.5, 0, -0.5), (0, 0.3, 0), (0, -0.3, 0)):
    r = run(cmd)
    att = r["wz"] / cmd[2] if cmd[2] else r["vy"] / cmd[1]
    d = r["per"] - base["per"]
    order = torch.argsort(d)
    print(f"  cmd {cmd}: vx {r['vx']:+.2f} vy {r['vy']:+.2f} wz {r['wz']:+.3f} -> attainment {100 * att:5.1f} %; "
          f"wheel residual L {r['res'][0]:+.3f} R {r['res'][1]:+.3f} (feed-forward per side {HT * cmd[2] / RAD / SC:.3f})")
    print("      costs: " + ", ".join(f"{names[i]} {float(d[i]):+.2f}" for i in order[:5].tolist())
          + " | earns: " + ", ".join(f"{names[i]} {float(d[i]):+.2f}" for i in order[-4:].flip(0).tolist()))
print("B. scripted wheels, legs at zero action, pure yaw 0.8 rad/s:")
for g in (0.0, 1.0, 2.0, 3.0):
    r = run((0.0, 0.0, 0.8), policy=False, diff_gain=g)
    print(f"  differential x{g:.0f}: wz {r['wz']:+.3f} ({100 * r['wz'] / 0.8:.0f} %), vx {r['vx']:+.2f}, "
          f"reward vs standing still {float(r['per'].sum() - run((0.0, 0.0, 0.8), policy=False, diff_gain=0.0)['per'].sum()) if g else 0.0:+.2f}")
env.close()
