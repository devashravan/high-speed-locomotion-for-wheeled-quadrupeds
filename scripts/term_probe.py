#!/usr/bin/env python3
"""How often a policy ends an episode in a TRAINING task, and by which termination.

Builds the task's env (payload, pushes, friction and commands as in training), rolls a
TorchScript policy out and counts each termination, with the command and speed at that moment.
``--noise`` adds Gaussian action noise (training runs at a std of about 0.3).

    python scripts/term_probe.py runs/p3_soup/soup_13500_14799_17000_jit.pt --task-cfg phase4_track
    python scripts/term_probe.py <jit.pt> --task-cfg phase4_track --no-push --no-payload --noise 0.3

``--task-cfg NAME`` loads ``config/dhav1w/NAME_env_cfg.py::dhav1w_NAME_env_cfg``.

The terrain is a finite grid with a flat apron and nothing beyond it, and robots spawn with a
random yaw. One that runs straight for long enough drives off the apron's outer edge and ends as
``fell_over`` / ``bad_root_state`` / ``base_contact`` on the way down. Each ending is therefore
split by where the root was: ``off the world`` (within ``--edge-margin`` of the outer edge, or
past it) or ``on the terrain``. Only the second kind is a policy failure. ``--init-level N``
spawns on rows 0..N (training sits near row 6; the default 0 puts every robot on the first row,
62 m from the -x edge).

For the endings on the terrain a second line says what the robot was doing: how long after a
forward-command change (and whether it was speeding up or slowing), its sideways speed and yaw
rate, which way it tipped, and which two wheel axles were closest.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import warnings
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]


def world_half_extent(gen) -> tuple[float, float]:
    """Half size [m] in x and y of the terrain grid plus its apron (centred on the origin).
    A curriculum grid has one column per sub-terrain whatever ``num_cols`` says."""
    cols = len(gen.sub_terrains) if gen.curriculum else gen.num_cols
    return (gen.num_rows * gen.size[0] / 2 + gen.border_width,
            cols * gen.size[1] / 2 + gen.border_width)


def off_world(pos_xy: torch.Tensor, half: tuple[float, float], margin: float = 1.5) -> torch.Tensor:
    """True where a root is within ``margin`` of the apron's outer edge or past it."""
    return (pos_xy[:, 0].abs() > half[0] - margin) | (pos_xy[:, 1].abs() > half[1] - margin)


class CommandTracker:
    """Per env: steps since the forward command last changed, and its value before that change.
    A new episode (age 0) counts as a change from 0 (standing start)."""

    def __init__(self, num_envs: int, device="cpu", tol: float = 0.2) -> None:
        self.tol = tol
        self.last_x = torch.zeros(num_envs, device=device)
        self.prev_x = torch.zeros(num_envs, device=device)
        self.chg_age = torch.zeros(num_envs, dtype=torch.long, device=device)

    def update(self, cmd_x: torch.Tensor, age: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fresh = age == 0
        changed = ((cmd_x - self.last_x).abs() > self.tol) & ~fresh
        self.prev_x = torch.where(fresh, torch.zeros_like(cmd_x),
                                  torch.where(changed, self.last_x, self.prev_x))
        self.chg_age = torch.where(fresh | changed, age.long(), self.chg_age)
        self.last_x = torch.where(fresh | changed, cmd_x, self.last_x)
        return age.long() - self.chg_age, self.prev_x.clone()


def pair_names(legs) -> list[str]:
    return [f"{legs[i]}-{legs[j]}" for i in range(len(legs)) for j in range(i + 1, len(legs))]


def closest_pair(axle_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``axle_pos [N, L, 3]`` -> (index into :func:`pair_names`, distance [m]) of the two
    axles nearest to each other."""
    n = axle_pos.shape[1]
    i, j = torch.triu_indices(n, n, offset=1, device=axle_pos.device)
    d = torch.linalg.norm(axle_pos[:, i] - axle_pos[:, j], dim=-1)
    dist, idx = d.min(dim=1)
    return idx, dist


TILTS = ("nose down", "nose up", "rolled")


def tilt_direction(gravity_b: torch.Tensor) -> torch.Tensor:
    """Index into :data:`TILTS` from the gravity direction in the body frame (upright: -z)."""
    gx, gy = gravity_b[:, 0], gravity_b[:, 1]
    return torch.where(gy.abs() > gx.abs(), torch.full_like(gx, 2, dtype=torch.long),
                       (gx < 0).long())


def _detail(rows: torch.Tensor, pairs: list[str]) -> str:
    """One line for the on-terrain endings of a termination. Columns of ``rows``:
    since [steps], prev cmd x, cmd x, vy, wz, tilt index, pair index, pair distance, row,
    yaw command."""
    since, prev, cmd, vy, wz, tilt, pair, dist, row, wz_cmd = rows.T
    n = len(rows)
    early, mid = since < 50, (since >= 50) & (since < 100)
    up = cmd > prev
    out = (f"after a command change: {int(early.sum())} within 1 s "
           f"({int((early & up).sum())} speeding up, {int((early & ~up).sum())} slowing), "
           f"{int(mid.sum())} at 1-2 s, {n - int(early.sum()) - int(mid.sum())} later; "
           f"|sideways speed| mean {vy.abs().mean():.2f} m/s ({int((vy.abs() > 1.0).sum())} above 1.0); "
           f"|yaw rate| mean {wz.abs().mean():.2f} rad/s ({int((wz.abs() > 2.0).sum())} above 2.0), "
           f"|yaw command| mean {wz_cmd.abs().mean():.2f} ({int((wz_cmd.abs() > 0.2).sum())} above 0.2, "
           f"{int((wz * wz_cmd < 0).sum())} turning against it); tilt: "
           + ", ".join(f"{name} {int((tilt == k).sum())}" for k, name in enumerate(TILTS)))
    near = []
    for k in torch.unique(pair).tolist():
        m = pair == k
        near.append((int(m.sum()), f"{pairs[int(k)]} {int(m.sum())} ({dist[m].mean():.2f} m)"))
    out += "; closest axles: " + ", ".join(t for _, t in sorted(near, reverse=True))
    return out + f"; terrain row mean {row.mean():.1f}"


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
    ap.add_argument("--init-level", type=int, default=0, help="spawn on terrain rows 0..N")
    ap.add_argument("--edge-margin", type=float, default=1.5,
                    help="[m] an ending this close to the apron's outer edge counts as off the world")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO))
    from mjlab.envs import ManagerBasedRlEnv

    mod = importlib.import_module(f"xterra_loco.mjlab.tasks.velocity.config.dhav1w.{args.task_cfg}_env_cfg")
    cfg = getattr(mod, f"dhav1w_{args.task_cfg}_env_cfg")(stage=5)
    cfg.scene.num_envs = args.envs
    gen = cfg.scene.terrain.terrain_generator
    gen.num_rows = args.rows
    cfg.scene.terrain.max_init_terrain_level = min(args.init_level, args.rows - 1)
    half = world_half_extent(gen)
    terrain_names = list(gen.sub_terrains)
    if args.no_push:
        cfg.events.pop("push_force", None)
    if args.no_payload:
        inertia = cfg.events["base_inertia"]
        inertia.params = {**inertia.params, "zero_frac": 1.0, **({"corner_frac": 0.0} if "corner_frac" in inertia.params else {})}
        for k in ("payload_full_cases", "payload_ps_uniform"):   # Phase4-Deploy / Stab PS payload events
            cfg.events.pop(k, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = ManagerBasedRlEnv(cfg, device=args.device)
    policy = torch.jit.load(str(args.policy), map_location=args.device).eval()
    obs, _ = env.reset()
    terms = env.termination_manager
    names = [n for n in terms.active_terms if n != "time_out"]
    timeouts = {n for n in names if terms.get_term_cfg(n).time_out}   # e.g. out_of_bounds
    twist = env.command_manager.get_term("twist")
    robot = env.scene["robot"]
    types = env.scene.terrain.terrain_types.long()
    n_types = len(terrain_names)
    envs_on = torch.bincount(types, minlength=n_types).tolist()
    count = {n: 0 for n in names}
    off = {n: 0 for n in names}
    by_terrain = {n: [0] * n_types for n in names}
    cmd_at, v_at, step_at = ({n: [] for n in names} for _ in range(3))
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfgs import AXLE_SITES, LEG_ORDER
    axle_ids, _ = robot.find_sites(AXLE_SITES, preserve_order=True)
    pairs = pair_names(LEG_ORDER)
    tracker = CommandTracker(args.envs, device=env.device)
    detail = {n: [] for n in names}
    torch.manual_seed(0)
    for _ in range(args.steps):
        with torch.no_grad():
            act = policy(obs["actor"])
            if args.noise > 0:
                act = act + args.noise * torch.randn_like(act)
        v = robot.data.root_link_lin_vel_b[:, 0].clone()
        cmd = twist.vel_command_b[:, 0].clone()
        age = env.episode_length_buf.clone()
        gone = off_world(robot.data.root_link_pos_w[:, :2], half, args.edge_margin)
        since, prev = tracker.update(cmd, age)
        pair, dist = closest_pair(robot.data.site_pos_w[:, axle_ids, :])
        state = torch.stack((
            since.float(), prev, cmd, robot.data.root_link_lin_vel_b[:, 1],
            robot.data.root_link_ang_vel_b[:, 2],
            tilt_direction(robot.data.projected_gravity_b).float(), pair.float(), dist,
            env.scene.terrain.terrain_levels.float(), twist.vel_command_b[:, 2]), dim=1)
        obs, *_ = env.step(act)
        for n in names:
            hit = terms.get_term(n)
            if hit.any():
                count[n] += int(hit.sum())
                off[n] += int((hit & gone).sum())
                hit = hit & ~gone          # the statistics below: endings on the terrain only
                for t in types[hit].tolist():
                    by_terrain[n][t] += 1
                cmd_at[n] += cmd[hit].tolist()
                v_at[n] += v[hit].tolist()
                step_at[n] += age[hit].tolist()
                detail[n].append(state[hit].cpu())
    total = args.envs * args.steps
    print(f"\ntask {args.task_cfg}: {args.envs} envs x {args.steps} steps ({args.steps * 0.02:.0f} s), "
          f"action noise {args.noise:g}, pushes {'off' if args.no_push else 'on'}, "
          f"payload {'off' if args.no_payload else 'on'}, forward cap {twist.cfg.ranges.lin_vel_x[1]:.1f} m/s, "
          f"spawn rows 0-{cfg.scene.terrain.max_init_terrain_level}; world half size "
          f"{half[0]:.0f} x {half[1]:.0f} m")
    on_total = [0] * n_types
    for n in names:
        if n in timeouts:
            print(f"  {n:16s} {count[n]:5d} endings, a timeout (not counted as a fall in training)")
            continue
        on = count[n] - off[n]
        on_total = [a + b for a, b in zip(on_total, by_terrain[n])]
        line = (f"  {n:16s} {count[n]:5d} endings: {off[n]:4d} off the world, {on:4d} on the terrain "
                f"= {on / total * 1500:5.3f} per 30 s episode")
        if on:
            c, v, s = (torch.tensor(x[n], dtype=torch.float) for x in (cmd_at, v_at, step_at))
            line += (f"   command mean {c.mean():.1f} m/s ({(c >= 3.5).float().mean():.0%} at 3.5 or more), "
                     f"speed mean {v.mean():.1f}; step in episode p10 / p50 / p90 "
                     f"{s.quantile(0.1):.0f} / {s.quantile(0.5):.0f} / {s.quantile(0.9):.0f}; by terrain "
                     + ", ".join(f"{terrain_names[t]} {c}" for t, c in enumerate(by_terrain[n]) if c))
        print(line)
        if on:
            print("      " + _detail(torch.cat(detail[n]), pairs))
    print("  on-terrain endings per 30 s episode, by spawn terrain: " + ", ".join(
        f"{terrain_names[t]} {on_total[t] / max(envs_on[t], 1) / args.steps * 1500:.3f} ({envs_on[t]} envs)"
        for t in range(n_types)))
    env.close()


if __name__ == "__main__":
    main()
