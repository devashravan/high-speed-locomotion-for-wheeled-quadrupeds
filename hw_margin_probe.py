"""Hardware-margin probe: the sim2sim evaluator's hardware checks, measured in
the TRAINING sim (mjlab), so a stage can tell whether its rewards see them.

A JIT policy in the LegClear task (flat ground, straight fixed forward command,
no pushes, no payload unless --payload, mean actions). After a run-up it logs
every policy step, per joint:

- calf / thigh / hip: margin to the HARD joint range (negative = past the stop),
  share of steps past it;
- |dq| over the actuator's no-load speed (peak, p99, share of steps > 1.0);
- torque use on the DcMotor curve (``dc_torque_use``: 1 = on the bound):
  peak |tau| over the effort limit, share of steps with use >= 0.99;
- wheels: share of steps on the torque-speed bound (use >= 0.99), |dq| / v_nl.

Note: sampled at the policy rate (50 Hz), the evaluator at the physics rate,
so peaks here are lower bounds.

    python hw_margin_probe.py --policy runs/legclear_cands/model_35900_jit.pt --speeds 5.5,6.0
"""

import argparse

import numpy as np
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfgs import LEG_ORDER
from xterra_loco.mjlab.tasks.velocity.mdp.rewards import dc_torque_use

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True, help="12-frame JIT policy")
ap.add_argument("--task", default="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearH12BlendXml-Dhav1w-Phase1")
ap.add_argument("--speeds", default="5.5,6.0")
ap.add_argument("--device", default="cpu")
ap.add_argument("--num_envs", type=int, default=16)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--warmup", type=int, default=125)
args = ap.parse_args()


def make_env(v: float):
    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    tg = cfg.scene.terrain.terrain_generator
    tg.sub_terrains = {"flat": tg.sub_terrains["flat"]}
    tg.sub_terrains["flat"].proportion = 1.0
    tg.num_rows = tg.num_cols = 2
    for k in list(cfg.curriculum):
        cfg.curriculum.pop(k)
    for k in ("push_force", "push_robot", "yaw_moment", "friction_change", "payload", "base_inertia"):
        cfg.events.pop(k, None)
    t = cfg.commands["twist"]
    t.terrain_speed_caps, t.terrain_yaw_caps, t.terrain_cap_metrics = {}, {}, False
    for name, r in cfg.rewards.items():
        if isinstance(r.params, dict) and "_gains" in r.params:
            r.params["_gains"] = {}
    t.heading_command, t.resampling_time_range = False, (1e9, 1e9)
    for k in vars(t):
        if k.startswith("rel_") and k.endswith("_envs"):
            setattr(t, k, 0.0)
    t.sprint_range = (v, v)
    t.ranges.lin_vel_x, t.ranges.lin_vel_y, t.ranges.ang_vel_z, t.ranges.heading = (v, v), (0.0, 0.0), (0.0, 0.0), None
    cfg.episode_length_s = 1e6
    return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device), clip_actions=100.0)


for v in (float(s) for s in args.speeds.split(",")):
    env = make_env(v)
    u = env.unwrapped
    rob = u.scene["robot"]
    names = [f"{leg}_{j}_joint" for j in ("hip", "thigh", "calf", "wheel") for leg in LEG_ORDER]
    jids = [rob.joint_names.index(n) for n in names]
    vnl = np.ones(len(names)) * np.inf
    eff = np.ones(len(names))
    for a in rob.actuators:
        for jid in a.target_ids:
            n = rob.joint_names[int(jid)]
            if n in names:
                vnl[names.index(n)] = float(a.cfg.velocity_limit)
                eff[names.index(n)] = float(a.cfg.effort_limit)
    lim = rob.data.joint_pos_limits[0, jids].cpu().numpy()  # hard range [J, 2]
    pol = torch.jit.load(args.policy, map_location=args.device).eval()
    obs = env.get_observations()
    Q, DQ, TAU, USE, VX, ALIVE = [], [], [], [], [], []
    with torch.no_grad():
        for k in range(args.steps):
            obs, _, dones, _ = env.step(pol(obs["actor"]))
            if k < args.warmup:
                continue
            Q.append(rob.data.joint_pos[:, jids].cpu().numpy())
            DQ.append(rob.data.joint_vel[:, jids].cpu().numpy())
            TAU.append(rob.data.qfrc_actuator[:, jids].cpu().numpy())
            USE.append(dc_torque_use(u, rob, jids).cpu().numpy())
            VX.append(rob.data.root_link_lin_vel_b[:, 0].cpu().numpy())
            ALIVE.append(~dones.bool().cpu().numpy())
    env.close()
    q, dq, tau, use = np.stack(Q), np.stack(DQ), np.stack(TAU), np.stack(USE)
    alive = np.cumprod(np.stack(ALIVE), axis=0).astype(bool)
    vx = np.stack(VX)[alive]
    print(f"\n=== cmd {v:g} m/s: vx {vx.mean():.2f}, falls {int((~alive[-1]).sum())}/{alive.shape[1]}")
    print(f"{'joint':16s} {'stop margin min':>15s} {'past stop':>9s} {'dq/vnl pk/p99':>14s} {'>vnl':>6s} "
          f"{'tau/eff pk':>10s} {'on bound':>8s}")
    for j, n in enumerate(names):
        a = alive
        qj, dqj, tj, uj = q[..., j][a], dq[..., j][a], tau[..., j][a], use[..., j][a]
        margin = np.minimum(qj - lim[j, 0], lim[j, 1] - qj)
        past = (margin < 0).mean()
        frac = np.abs(dqj) / vnl[j]
        stop = f"{margin.min() * 1e3:8.0f} mrad" if "wheel" not in n else "     n/a"
        print(f"{n:16s} {stop:>15s} {past * 100:8.1f}% {frac.max():6.2f}/{np.percentile(frac, 99):5.2f} "
              f"{(frac > 1).mean() * 100:5.1f}% {np.abs(tj).max() / eff[j]:9.2f} {(uj >= 0.99).mean() * 100:7.1f}%")
