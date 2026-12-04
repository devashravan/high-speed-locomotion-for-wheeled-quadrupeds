#!/usr/bin/env python3
"""How often a policy ends an episode in a TRAINING task, and by which termination.

Builds the task's env (payload, pushes, friction and commands as in training), rolls a
TorchScript policy out and counts each termination, with the command and speed at that moment.
``--noise`` adds Gaussian action noise (training runs at a std of about 0.3).

    python scripts/term_probe.py runs/p3_soup/soup_13500_14799_17000_jit.pt --task-cfg phase4_track
    python scripts/term_probe.py <jit.pt> --task-cfg phase4_track --no-push --no-payload --noise 0.3

``--task-cfg NAME`` loads ``config/dhav1w/NAME_env_cfg.py::dhav1w_NAME_env_cfg``. Robots that
outrun the small terrain grid fall off its edge late in the run; those show up as ``fell_over`` /
``bad_root_state`` endings in the last seconds and are not policy failures.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import warnings
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path, help="TorchScript policy (model_N_jit.pt)")
    ap.add_argument("--task-cfg", default="phase4_track")
    ap.add_argument("--steps", type=int, default=750, help="env steps (50 per second)")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--rows", type=int, default=4, help="terrain rows (difficulty levels) to build")
    ap.add_argument("--noise", type=float, default=0.0, help="action noise std")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--no-payload", action="store_true")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO))
    from mjlab.envs import ManagerBasedRlEnv

    mod = importlib.import_module(f"xterra_loco.mjlab.tasks.velocity.config.dhav1w.{args.task_cfg}_env_cfg")
    cfg = getattr(mod, f"dhav1w_{args.task_cfg}_env_cfg")(stage=5)
    cfg.scene.num_envs = args.envs
    cfg.scene.terrain.terrain_generator.num_rows = args.rows
    if args.no_push:
        cfg.events.pop("push_force", None)
    if args.no_payload:
        inertia = cfg.events["base_inertia"]
        inertia.params = {**inertia.params, "zero_frac": 1.0, **({"corner_frac": 0.0} if "corner_frac" in inertia.params else {})}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = ManagerBasedRlEnv(cfg, device=args.device)
    policy = torch.jit.load(str(args.policy), map_location=args.device).eval()
    obs, _ = env.reset()
    terms = env.termination_manager
    names = [n for n in terms.active_terms if n != "time_out"]
    twist = env.command_manager.get_term("twist")
    robot = env.scene["robot"]
    count = {n: 0 for n in names}
    cmd_at, v_at, step_at = ({n: [] for n in names} for _ in range(3))
    torch.manual_seed(0)
    for _ in range(args.steps):
        with torch.no_grad():
            act = policy(obs["actor"])
            if args.noise > 0:
                act = act + args.noise * torch.randn_like(act)
        v = robot.data.root_link_lin_vel_b[:, 0].clone()
        cmd = twist.vel_command_b[:, 0].clone()
        age = env.episode_length_buf.clone()
        obs, *_ = env.step(act)
        for n in names:
            hit = terms.get_term(n)
            if hit.any():
                count[n] += int(hit.sum())
                cmd_at[n] += cmd[hit].tolist()
                v_at[n] += v[hit].tolist()
                step_at[n] += age[hit].tolist()
    total = args.envs * args.steps
    print(f"\ntask {args.task_cfg}: {args.envs} envs x {args.steps} steps ({args.steps * 0.02:.0f} s), "
          f"action noise {args.noise:g}, pushes {'off' if args.no_push else 'on'}, "
          f"payload {'off' if args.no_payload else 'on'}, forward cap {twist.cfg.ranges.lin_vel_x[1]:.1f} m/s")
    for n in names:
        line = f"  {n:16s} {count[n]:5d} endings = {count[n] / total * 1500:5.2f} per 30 s episode"
        if count[n]:
            c, v, s = (torch.tensor(x[n], dtype=torch.float) for x in (cmd_at, v_at, step_at))
            line += (f"   command mean {c.mean():.1f} m/s ({(c >= 3.5).float().mean():.0%} at 3.5 or more), "
                     f"speed mean {v.mean():.1f}; step in episode p10 / p50 / p90 "
                     f"{s.quantile(0.1):.0f} / {s.quantile(0.5):.0f} / {s.quantile(0.9):.0f}")
        print(line)
    env.close()


if __name__ == "__main__":
    main()
