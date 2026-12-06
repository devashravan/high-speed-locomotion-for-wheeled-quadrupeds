#!/usr/bin/env python3
"""Zero-residual stability rollout of the TG teacher env (spec 9 step 2, Task 7 ruling).

The teacher env in play mode, but with the TRAINING actuator delay (play builds the robot without
it), on a flat plane; the residual is held at 0 under ``torch.inference_mode``, so the robot runs
the open-loop trajectory generator alone. Every env starts from standstill with the twist pinned
to ``--cmd`` straight ahead and the gait clock pinned to one cell (``set_fixed``) per row.

Gate: PASS iff >= ``--survive`` (90 %) of the envs run the full ``--seconds`` without a
termination, on every row. Lock, duty, speed and pitch are recorded, not gated: open loop the
robot sits nose-up and the gait lock is the policy's job (the section 7 training go/no-go).

Per row it prints: survival, terminations, phase lock (``GaitClockCommand.lock_now`` over alive
env-steps), duty (fraction of alive env-steps with wheel contact > 10 N, mean over legs) against
the planned 1 - s, mean forward body speed, mean projected-gravity x (body pitch; -0.37 is about
22 deg nose-up) and the stance clamp fraction (``tg_clamp_frac_sum / cnt``). The second line
repeats lock / duty / speed / gx over the last half of the rollout.

    PYTHONUTF8=1 .venv/Scripts/python.exe scripts/tg_zero_residual_rollout.py            # 3 rows
    PYTHONUTF8=1 .venv/Scripts/python.exe scripts/tg_zero_residual_rollout.py --row trot --f 2.5 --s 0.65 --h_s 0.05
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import warnings

CENTRE_CELLS = {  # library v2.1 centre cell per row: (f, s, h_s)
    "trot": (2.5, 0.675, 0.05),
    "bound": (2.5, 0.65, 0.05),
    "gallop": (2.5, 0.725, 0.05),
}


def _parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--row", default="all", choices=("all", *CENTRE_CELLS),
                   help="gait row; 'all' runs every row at its centre cell")
    p.add_argument("--f", type=float, default=None, help="clock frequency [Hz] (single row only)")
    p.add_argument("--s", type=float, default=None, help="swing fraction (single row only)")
    p.add_argument("--h_s", type=float, default=None, help="swing lift [m] (single row only)")
    p.add_argument("--cmd", type=float, default=5.0, help="forward command [m/s]")
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--survive", type=float, default=0.90, help="pass bar: surviving env fraction")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)
    if args.row == "all" and any(v is not None for v in (args.f, args.s, args.h_s)):
        p.error("--f / --s / --h_s need a single --row")
    return args


def build_env(n: int, cmd: float, seconds: float, device: str):
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_ARTICULATION_DELAYED
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import (
        dhav1w_phase3_tg_teacher_env_cfg,
    )

    cfg = dhav1w_phase3_tg_teacher_env_cfg(play=True, clock_mode="fixed")
    cfg.scene.num_envs = n
    # the training actuator delay (play builds the undelayed robot)
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, articulation=DHAV1W_ARTICULATION_DELAYED)
    # flat plane
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.events.pop("randomize_terrain", None)
    # straight ahead at cmd from standstill, no resample, no time-out inside the rollout
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (cmd, cmd)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    twist.ranges.heading = None
    twist.heading_command = False
    twist.resampling_time_range = (1.0e9, 1.0e9)
    for lane in ("rel_standing_envs", "rel_heading_envs", "rel_sprint_envs", "rel_atcap_envs",
                 "rel_lowspeed_envs", "rel_probe_envs", "rel_axis_only_envs"):
        if hasattr(twist, lane):
            setattr(twist, lane, 0.0)
    if "reset_base" in cfg.events:
        cfg.events["reset_base"].params["velocity_range"] = {}
    cfg.episode_length_s = seconds + 10.0
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        return ManagerBasedRlEnv(cfg, device=device)


def run_cell(env, row: str, f: float, s: float, h_s: float, seconds: float) -> dict:
    """One rollout at zero residual; caller holds ``torch.inference_mode``."""
    import torch

    clock = env.command_manager.get_term("gait_clock")
    clock.cfg.mode = "fixed"
    clock.cfg.fixed = (row, float(f), float(s), float(h_s))
    env.reset()
    robot = env.scene["robot"]
    contact = env.scene[clock.cfg.contact_sensor_name]
    n, dev = env.num_envs, env.device
    zero = torch.zeros(n, env.action_manager.total_action_dim, device=dev)
    steps = int(round(seconds / env.step_dt))
    half = steps // 2
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    terms = 0
    acc = {k: torch.zeros(2, device=dev) for k in ("lock", "duty", "vx", "gx", "cnt", "alive")}
    for t in range(steps):
        _, _, terminated, _, _ = env.step(zero)
        terms += int(terminated.sum())
        alive &= ~terminated
        a = alive.float()
        stance = (contact.data.force.norm(dim=-1) > clock.cfg.contact_threshold).float().mean(dim=1)
        on = clock.on.float() * a
        for i in ((0, 1) if t >= half else (0,)):
            acc["lock"][i] += (clock.lock_now() * on).sum()
            acc["duty"][i] += (stance * on).sum()
            acc["cnt"][i] += on.sum()
            acc["vx"][i] += (robot.data.root_link_lin_vel_b[:, 0] * a).sum()
            acc["gx"][i] += (robot.data.projected_gravity_b[:, 0] * a).sum()
            acc["alive"][i] += a.sum()
    m = clock.metrics  # episode accumulators since the reset above (envs that terminated restarted)
    clamp = float(m["tg_clamp_frac_sum"][alive].sum() / m["tg_clamp_frac_cnt"][alive].sum().clamp(min=1.0))
    cnt = acc["cnt"].clamp(min=1.0)
    n_alive = acc["alive"].clamp(min=1.0)
    return {
        "row": row, "f": f, "s": s, "h_s": h_s,
        "survive": float(alive.float().mean()), "terminations": terms,
        "lock": (acc["lock"] / cnt).tolist(), "duty": (acc["duty"] / cnt).tolist(),
        "vx": (acc["vx"] / n_alive).tolist(),
        "gx": (acc["gx"] / n_alive).tolist(),
        "clamp": clamp,
    }


def main(argv=None) -> int:
    args = _parse(argv)
    import torch

    if args.row == "all":
        cells = [(r, *c) for r, c in CENTRE_CELLS.items()]
    else:
        f0, s0, h0 = CENTRE_CELLS[args.row]
        cells = [(args.row, args.f if args.f is not None else f0, args.s if args.s is not None else s0,
                  args.h_s if args.h_s is not None else h0)]
    env = build_env(args.envs, args.cmd, args.seconds, args.device)
    # resets stay inside inference_mode once a step ran there (mjlab's actuator DelayBuffer)
    with torch.inference_mode():
        delays = sorted({(a.delay_min_lag, a.delay_max_lag)
                         for a in env.cfg.scene.entities["robot"].articulation.actuators
                         if getattr(a, "delay_max_lag", 0)})
        print(f"[INFO] zero-residual rollout: {args.envs} envs, {args.seconds:g} s, cmd {args.cmd:g} m/s, "
              f"flat, play mode, actuator delay lags {delays} substeps, terminations "
              f"{list(env.termination_manager.active_terms)}")
        results = [run_cell(env, *cell, args.seconds) for cell in cells]
        env.close()

    print()
    hdr = (f"{'row':7s} {'f':>4s} {'s':>6s} {'h_s':>5s} | {'survive':>7s} {'terms':>5s} | {'lock':>5s} "
           f"{'duty':>5s} {'1-s':>5s} | {'vx m/s':>6s} {'gx':>6s} | {'clamp':>5s}")
    print(hdr)
    print("-" * len(hdr))
    ok = True
    for r in results:
        passed = r["survive"] >= args.survive
        ok &= passed
        print(f"{r['row']:7s} {r['f']:4.2f} {r['s']:6.3f} {r['h_s']:5.3f} | {r['survive']:7.0%} "
              f"{r['terminations']:5d} | {r['lock'][0]:5.2f} {r['duty'][0]:5.2f} {1 - r['s']:5.3f} | "
              f"{r['vx'][0]:6.2f} {r['gx'][0]:6.2f} | {r['clamp']:5.3f}  {'PASS' if passed else 'FAIL'}")
        print(f"{'  last half':27s} | {'':13s} | {r['lock'][1]:5.2f} {r['duty'][1]:5.2f} {'':5s} | "
              f"{r['vx'][1]:6.2f} {r['gx'][1]:6.2f} |")
    print()
    print(f"GATE {'PASS' if ok else 'FAIL'}: >= {args.survive:.0%} of envs survive {args.seconds:g} s "
          f"at {args.cmd:g} m/s on every row")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
