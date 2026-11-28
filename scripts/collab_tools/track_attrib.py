"""Tracking-reward attribution (ChatGPT Round 71, Branch T diagnosis). Rolls a policy in the training env (Arm20g task)
with the twist command forced to (c, 0, 0) for every env, and on flat, unloaded, settled samples (>= 4 s since reset,
target not capped) reports:
  - achieved forward speed (mean, p10, p90)
  - every reward term's weighted contribution per second (weight x value; the reward manager's per-step value / dt)
  - COUNTERFACTUAL: the stateless command-dependent terms re-evaluated on the SAME physical state with the command
    replaced by c' (c' = c - 1, c - 0.5, c, c + 0.5, c + 1, and the achieved mean speed) -> which command the reward
    prefers for the motion actually produced. Stateful terms (directional_progress, track_avg_lin_vel_xy, ...) are
    reported only for the real command.
Usage: track_attrib.py <policy jit> [commands=3,4,5,6] [num_envs=512] [steps=400]"""
import sys

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20g_env_cfg as g

pol_p = sys.argv[1]
cmds = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "3,4,5,6").split(",")]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 512
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 400
STATELESS = ("track_lin_vel_x", "track_lin_vel_x_lin", "track_lin_vel_y", "track_lin_vel_y_lin", "stance_retraction",
             "energy_eff", "flat_orientation", "base_height", "lin_vel_z", "ang_vel_xy", "action_rate", "smoothness",
             "joint_pos_penalty", "wheel_contact_cycles", "soft_landing", "touchdown_rim_match", "wheel_brake")

cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20g")
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(pol_p, map_location="cuda:0").eval()
rm = env.reward_manager
names = list(rm.active_terms)
tw = env.command_manager.get_term("twist")
dt = env.step_dt
term_cfg = {nm: rm.get_term_cfg(nm) for nm in names}
for c in cmds:
    obs, _ = env.reset()
    acc = torch.zeros(len(names), device=env.device)
    cf_keys = [c - 1.0, c - 0.5, c, c + 0.5, c + 1.0]
    cf = {}
    vs, cnt = [], 0
    with torch.no_grad():
        for i in range(steps):
            tw.vel_command_b[:] = torch.tensor([c, 0.0, 0.0], device=env.device)
            obs, *_ = env.step(pol(obs["actor"]))
            tw.vel_command_b[:] = torch.tensor([c, 0.0, 0.0], device=env.device)
            m = (env.episode_length_buf.float() * dt >= 4.0) & g._flat_tile(env) & ~g._loaded(env) \
                & ((tw.target_command[:, 0] - c).abs() < 1e-3)
            if not m.any():
                continue
            vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
            vs.append(vx[m].cpu())
            cnt += int(m.sum())
            acc += rm._step_reward[m].sum(0)
            vmean = float(torch.cat(vs).mean())
            for cp in cf_keys + ["vmean"]:
                cval = vmean if cp == "vmean" else cp
                tw.vel_command_b[:] = torch.tensor([cval, 0.0, 0.0], device=env.device)
                for nm in STATELESS:
                    if nm not in term_cfg:
                        continue
                    tc = term_cfg[nm]
                    val = tc.func(env, **tc.params) * tc.weight
                    d = cf.setdefault(cp, {}).setdefault(nm, [0.0, 0])
                    d[0] += float(val[m].sum())
                    d[1] += int(m.sum())
            tw.vel_command_b[:] = torch.tensor([c, 0.0, 0.0], device=env.device)
    v = torch.cat(vs) if vs else torch.zeros(1)
    print(f"=== command {c}: samples {cnt}, achieved vx mean {float(v.mean()):.2f} p10 {float(v.quantile(0.1)):.2f} "
          f"p90 {float(v.quantile(0.9)):.2f}")
    per = {nm: float(acc[j] / max(cnt, 1)) for j, nm in enumerate(names)}
    top = sorted(per.items(), key=lambda kv: -abs(kv[1]))
    print("  real-command reward per s (weighted), largest 20: " + ", ".join(f"{k} {v:+.3f}" for k, v in top[:20]))
    print(f"  total per s {sum(per.values()):+.3f}")
    for cp in cf_keys + ["vmean"]:
        dd = cf.get(cp, {})
        tot = sum(a / max(b, 1) for a, b in dd.values())
        lab = f"c'={cp:.2f}" if cp != "vmean" else f"c'=achieved {vmean:.2f}"
        print(f"  CF {lab}: stateless command terms sum {tot:+.3f}  | " +
              ", ".join(f"{k} {a / max(b, 1):+.3f}" for k, (a, b) in dd.items() if k.startswith(("track", "stance", "energy"))))
env.close()
