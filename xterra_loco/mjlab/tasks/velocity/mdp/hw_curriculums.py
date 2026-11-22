"""Hardware-ready line: speed curricula ported from teammates' branches (22 Nov).

- Manit (``manit``, Phase 6 / 6b): :func:`speed_grid_from_tracking`, a forward cap
  per (terrain column x difficulty bin) with its own exam, hysteresis and
  monotone-in-difficulty caps; :func:`speed_grid_with_ceiling` adds a per-column
  ceiling. Pair with :class:`.hw_commands.Phase6VelocityCommand`.
- Arpit (``Arpit_MoE``): :func:`wilson_bounds`, the Wilson score interval used to
  raise a cap only when the 95 % upper bound of the fall rate is under the bar;
  :func:`exam_env_mask`, a fixed group of envs that act with the policy mean so
  the speed exam scores the deployed policy, not its noisy samples.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# ---- Phase 6 (phase6_curriculums.py) ----


_WIN_KEYS = ("err", "mag", "cnt", "eps", "falls")


def _abs_up(cap: float, roll_limit: float, at_roll: float, slope: float) -> float:
    return at_roll + slope * max(0.0, cap - roll_limit)


def exam_decision(
    cap: float, rel_err: float, abs_err: float, fall_frac: float, *,
    roll_limit: float = 3.4,
    # below the rolling limit: Phase3's speed gate
    lo_promote_err: float = 0.20, lo_promote_abs: float = 0.15, lo_max_abs_up: float = 0.35,
    lo_demote_err: float = 0.40, lo_demote_abs: float = 0.30, lo_max_abs_down: float = 0.50,
    lo_fall_up: float = 0.08, lo_fall_down: float = 0.20,
    # above it
    hi_promote_err: float = 0.15, abs_up_at_roll: float = 0.35, abs_up_slope: float = 0.08,
    hi_demote_err: float = 0.30, abs_down_margin: float = 0.35,
    hi_fall_up: float = 0.06, hi_fall_down: float = 0.15,
    hard_fall_frac: float = 0.25,
) -> tuple[int, bool]:
    """Return (+1 raise / -1 lower / 0 hold, hard) for one cell's exam.

    ``hard`` marks a lower that skips the strike count (falls above
    ``hard_fall_frac``).
    """
    if fall_frac > hard_fall_frac:
        return -1, True
    if cap <= roll_limit:
        ok = (rel_err < lo_promote_err or abs_err < lo_promote_abs) and abs_err < lo_max_abs_up
        bad = (rel_err > lo_demote_err and abs_err > lo_demote_abs) or abs_err > lo_max_abs_down
        if ok and fall_frac < lo_fall_up:
            return 1, False
        if bad or fall_frac > lo_fall_down:
            return -1, False
        return 0, False
    a_up = _abs_up(cap, roll_limit, abs_up_at_roll, abs_up_slope)
    ok = rel_err < hi_promote_err and abs_err < a_up
    bad = rel_err > hi_demote_err or abs_err > a_up + abs_down_margin
    if ok and fall_frac < hi_fall_up:
        return 1, False
    if bad or fall_frac > hi_fall_down:
        return -1, False
    return 0, False


def seed_grid(
    names: list[str], num_bins: int, base: float, x_min: float,
    x_max_by_terrain: dict[str, float], seed_frac_by_terrain: dict[str, float],
    bin_decay: float,
) -> torch.Tensor:
    g = torch.zeros(len(names), num_bins)
    for c, n in enumerate(names):
        top = float(x_max_by_terrain.get(n, x_max_by_terrain.get("*", base)))
        frac = float(seed_frac_by_terrain.get(n, seed_frac_by_terrain.get("*", 1.0)))
        for b in range(num_bins):
            g[c, b] = min(top, max(x_min, base * frac * (1.0 - bin_decay * b)))
    return _monotone(g)


def _monotone(g: torch.Tensor) -> torch.Tensor:
    """Harder bins never get a higher cap than easier bins of the same column."""
    return torch.cummin(g, dim=1).values


def speed_grid_from_tracking(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_min: float = 0.5,
    x_reverse: float = 1.0,
    x_max_by_terrain: dict[str, float] | None = None,
    seed_frac_by_terrain: dict[str, float] | None = None,
    seed_discount: float = 0.75,
    bin_decay: float = 0.08,
    num_bins: int = 4,
    step: float = 0.1,
    min_count: int = 20000,
    min_episodes: int = 60,
    cooldown_steps: int = 720,
    demote_strikes: int = 2,
    exam_kwargs: dict | None = None,
) -> dict[str, torch.Tensor]:
    term = env.command_manager.get_term(command_name)
    assert term is not None and hasattr(term, "set_cap_grid"), "Phase6 needs Phase6VelocityCommand"
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator if terrain is not None else None
    names = list(gen.sub_terrains.keys()) if gen is not None else ["flat"]
    n_cells = len(names) * num_bins
    x_max_by_terrain = x_max_by_terrain or {"*": 9.0}
    seed_frac_by_terrain = seed_frac_by_terrain or {}
    exam_kwargs = exam_kwargs or {}

    # ---------------------------------------------------------------- state
    grid_list = getattr(env, "_xt_speed_grid", None)
    prev = getattr(env, "_xt_speed_cap_x", None)
    # The grid and the fleet cap are always written together (below), so they
    # disagree only when a checkpoint restored a fleet cap WITHOUT a grid -- a
    # Phase5 ``--resume_from``, which happens after the env built (and seeded)
    # the grid from the floor. Reseed from the restored cap then.
    stale = (grid_list is not None and prev is not None
             and abs(float(prev) - max(grid_list)) > 1e-6)
    if grid_list is None or len(grid_list) != n_cells or stale:
        base = float(prev) * seed_discount if prev is not None else x_min
        g = seed_grid(names, num_bins, base, x_min, x_max_by_terrain, seed_frac_by_terrain, bin_decay)
        env._xt_speed_grid = g.flatten().tolist()
        env._xt_speed_grid_last = [0] * n_cells
        env._xt_speed_grid_strikes = [0] * n_cells
        for k in _WIN_KEYS:
            setattr(env, f"_xt_speed_win6_{k}", [0.0] * n_cells)
        env._xt_speed_grid_stats = [[float("nan")] * 3 for _ in range(n_cells)]
        print(f"[INFO] Phase6 speed grid seeded from base {base:.2f} m/s:\n"
              + "\n".join(f"  {n:24s} " + " ".join(f"{v:4.1f}" for v in g[c].tolist())
                          for c, n in enumerate(names)))
    grid = torch.tensor(env._xt_speed_grid).view(len(names), num_bins)
    # Restored runs may come from a different step counter (carry-over): the
    # cooldown is relative to THIS run.
    step_now = int(env.common_step_counter)
    env._xt_speed_grid_last = [min(int(v), step_now) for v in env._xt_speed_grid_last]

    # ------------------------------------------------- pool finished episodes
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        cell = term.episode_cell[env_ids]
        valid = cell >= 0
        ids, cell = env_ids[valid], cell[valid]
        if ids.numel() > 0:
            cnt = term.metrics["band_x_cnt"][ids]
            # An episode takes part in the cell's fall count if it was scored in
            # the high band OR was commanded into it: a fall while still
            # accelerating (before settling ends) must count against the cap.
            fast = getattr(term, "episode_fast", None)
            asked = (cnt > 0) if fast is None else ((cnt > 0) | fast[ids])
            fell = env.termination_manager.terminated[ids] & asked
            vals = torch.stack((term.metrics["band_x_err"][ids], term.metrics["band_x_mag"][ids],
                                cnt, asked.float(), fell.float()))
            acc = torch.zeros(5, n_cells, device=vals.device).index_add_(1, cell, vals)
            acc = acc.tolist()  # one host sync
            for i, k in enumerate(_WIN_KEYS):
                w = getattr(env, f"_xt_speed_win6_{k}")
                setattr(env, f"_xt_speed_win6_{k}", [a + b for a, b in zip(w, acc[i])])

    # ------------------------------------------------------------- exams
    W = {k: getattr(env, f"_xt_speed_win6_{k}") for k in _WIN_KEYS}
    g = grid.flatten().tolist()
    changed = False
    for i in range(n_cells):
        if W["cnt"][i] < min_count or W["eps"][i] < min_episodes:
            continue
        rel = W["err"][i] / max(W["mag"][i], 1e-6)
        ab = W["err"][i] / max(W["cnt"][i], 1.0)
        ff = W["falls"][i] / max(W["eps"][i], 1.0)
        env._xt_speed_grid_stats[i] = [rel, ab, ff]
        for k in _WIN_KEYS:
            W[k][i] = 0.0
        if step_now - env._xt_speed_grid_last[i] < cooldown_steps:
            continue
        verdict, hard = exam_decision(g[i], rel, ab, ff, **exam_kwargs)
        if verdict < 0 and not hard:
            env._xt_speed_grid_strikes[i] += 1
            if env._xt_speed_grid_strikes[i] < demote_strikes:
                continue
        if verdict != 0:
            env._xt_speed_grid_strikes[i] = 0
            c = i // num_bins
            top = float(x_max_by_terrain.get(names[c], x_max_by_terrain.get("*", 9.0)))
            new = min(max(g[i] + verdict * step, x_min), top)
            if new != g[i]:
                g[i] = round(new, 4)
                env._xt_speed_grid_last[i] = step_now
                changed = True
        else:
            env._xt_speed_grid_strikes[i] = 0
    for k in _WIN_KEYS:
        setattr(env, f"_xt_speed_win6_{k}", W[k])
    grid = torch.tensor(g).view(len(names), num_bins)
    if changed:
        grid = _monotone(grid)
    env._xt_speed_grid = grid.flatten().tolist()

    # -------------------------------------------------- push to the command
    fleet = float(grid.max())
    env._xt_speed_cap_x = fleet  # the fleet max, for logs and older tools
    term.cfg.ranges.lin_vel_x = (-min(x_reverse, fleet), fleet)
    term.set_cap_grid(grid)

    # ----------------------------------------------------------------- logs
    out = {"speed_cap_x": torch.tensor(fleet)}
    for c, n in enumerate(names):
        out[f"cap/{n}/easy"] = torch.tensor(float(grid[c, 0]))
        out[f"cap/{n}/hard"] = torch.tensor(float(grid[c, -1]))
    flat = names.index("flat") if "flat" in names else 0
    rel, ab, ff = env._xt_speed_grid_stats[flat * num_bins]
    out["flat_easy/atcap_rel_err"] = torch.tensor(rel)
    out["flat_easy/atcap_abs_err"] = torch.tensor(ab)
    out["flat_easy/atcap_fall_frac"] = torch.tensor(ff)
    falls = [s[2] for s in env._xt_speed_grid_stats if s[2] == s[2]]
    if falls:
        out["atcap_fall_frac/worst_cell"] = torch.tensor(max(falls))
    return out


# ---- Phase 6b (phase6b_curriculums.py) ----


def speed_grid_with_ceiling(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str,
                            num_bins: int = 4, x_reverse: float = 1.0, **kwargs) -> dict[str, torch.Tensor]:
    out = speed_grid_from_tracking(env, env_ids, command_name, num_bins=num_bins, x_reverse=x_reverse, **kwargs)
    ceil = getattr(env, "_xt_speed_ceiling", None)
    grid_l = env._xt_speed_grid
    if ceil is None or len(ceil) != len(grid_l):
        return out
    g = [min(a, b) for a, b in zip(grid_l, ceil)]
    if g != grid_l:
        env._xt_speed_grid = g
        grid = torch.tensor(g).view(-1, num_bins)
        fleet = float(grid.max())
        env._xt_speed_cap_x = fleet
        term = env.command_manager.get_term(command_name)
        term.cfg.ranges.lin_vel_x = (-min(x_reverse, fleet), fleet)
        term.set_cap_grid(grid)
        gen = env.scene.terrain.cfg.terrain_generator if env.scene.terrain is not None else None
        names = list(gen.sub_terrains.keys()) if gen is not None else ["flat"]
        out["speed_cap_x"] = torch.tensor(fleet)
        for c, n in enumerate(names):
            out[f"cap/{n}/easy"] = torch.tensor(float(grid[c, 0]))
            out[f"cap/{n}/hard"] = torch.tensor(float(grid[c, -1]))
    out["ceiling_max"] = torch.tensor(float(max(ceil)))
    return out


# ---- Arpit (Arpit_MoE curriculums.py): Wilson bound and the mean-action exam group ----


def wilson_bounds(k: float, n: float, z: float) -> tuple[float, float]:
    """Wilson score bounds ``(lo, hi)`` on a binomial rate ``k / n``.

    ``z`` is the normal quantile of each one-sided bound (1.645: each bound
    holds with 95 %); ``z = 0`` returns the point estimate twice. Wilson rather
    than the normal-approximation interval because the rates judged here are
    near 0.1 with ~100-300 trials, where the normal interval's coverage is
    poor (Brown, Cai & DasGupta 2001, Statist. Sci. 16(2)).
    """
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(max(p * (1.0 - p) / n + z2 / (4.0 * n * n), 0.0)) / denom
    return max(centre - half, 0.0), min(centre + half, 1.0)


def exam_env_mask(env: "ManagerBasedRlEnv", frac: float, exam_terrains: tuple[str, ...] | None) -> torch.Tensor:
    """bool [num_envs]: ``round(frac * num_envs)`` envs spread evenly over those
    spawned on ``exam_terrains`` (all envs without a curriculum terrain)."""
    n = env.num_envs
    cand = torch.arange(n, device=env.device)
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator if terrain is not None else None
    if exam_terrains and gen is not None and getattr(terrain, "terrain_types", None) is not None:
        names = list(gen.sub_terrains.keys())
        keep = torch.zeros(n, dtype=torch.bool, device=env.device)
        for k in [names.index(t) for t in exam_terrains if t in names]:
            keep |= terrain.terrain_types == k
        cand = cand[keep]
    k = min(int(round(frac * n)), cand.numel())
    mask = torch.zeros(n, dtype=torch.bool, device=env.device)
    if k > 0:
        idx = torch.linspace(0, cand.numel() - 1, k, device=env.device).round().long()
        mask[cand[idx]] = True
    return mask
