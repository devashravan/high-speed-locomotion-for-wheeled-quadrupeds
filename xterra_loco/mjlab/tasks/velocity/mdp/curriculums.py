"""Speed curriculum keyed on terrain difficulty."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def speed_from_terrain_level(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_min: float,
    x_max: float,
) -> dict[str, torch.Tensor]:
    """Raise the forward speed ceiling as the fleet earns harder terrain.

    One ceiling for the whole fleet, linear in the mean terrain level:
    ``cap = x_min + (x_max - x_min) * mean_level / (max_level - 1)``. Terrain
    levels are promoted per environment by the ``terrain_levels`` curriculum,
    so this ties "how fast may I be asked to go" to "how rough a surface the
    fleet has shown it can cross".
    """
    del env_ids  # fleet-wide

    terrain = env.scene.terrain
    assert terrain is not None
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None

    levels = terrain.terrain_levels.float()
    span = max(int(terrain.max_terrain_level) - 1, 1)
    frac = (levels.mean() / span).clamp(0.0, 1.0)
    cap = x_min + (x_max - x_min) * float(frac)

    command_term.cfg.ranges.lin_vel_x = (-cap, cap)

    return {
        "speed_cap_x": torch.tensor(cap),
        "terrain_level_mean": levels.mean(),
    }


def terrain_levels_tracking(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    promote_ratio: float = 0.8,
    demote_ratio: float = 0.4,
    min_expected_m: float = 4.0,
    promote_ratio_by_terrain: dict[str, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Promote/demote terrain level on how much of the COMMANDED run was done.

    ``promote_ratio_by_terrain``: ``{sub-terrain name: ratio}`` overrides for
    envs spawned on those columns (a robot stepping up stairs at 0.4 m/s
    cannot cover 90 % of a 1 m/s command, but it did the job).

    mjlab's ``terrain_levels_vel`` promotes on a fixed net distance (half a
    tile). With short random-direction command segments net displacement is a
    random walk, so a fixed bar measures command luck, not skill: a perfect
    slow tracker fails it and a sloppy fast one passes. Here the bar is the
    displacement the command stream itself asked for,
    ``E = sum R(yaw) @ cmd_xy * dt`` (the twist term's ``expected_net_*``
    metrics, read before the command reset zeroes them), and

        r = (d . E/|E|) / |E|       d = actual net displacement

    Promote: not fallen, |E| >= min_expected_m, r >= promote_ratio.
    Demote:  fallen, or (|E| >= min_expected_m and r < demote_ratio).
    Episodes that asked for less than ``min_expected_m`` (standing, slow,
    circling) test nothing and leave the level alone.
    """
    terrain = env.scene.terrain
    assert terrain is not None
    term = env.command_manager.get_term(command_name)
    assert term is not None
    robot = env.scene["robot"]

    actual = robot.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    expected = torch.stack(
        (term.metrics["expected_net_dx"][env_ids], term.metrics["expected_net_dy"][env_ids]),
        dim=1,
    )
    exp_norm = torch.norm(expected, dim=1)
    progress = (actual * expected).sum(dim=1) / exp_norm.clamp(min=1e-6)
    ratio = progress / exp_norm.clamp(min=1e-6)

    fell = env.termination_manager.terminated[env_ids]
    tested = exp_norm >= min_expected_m
    up_bar = torch.full_like(ratio, float(promote_ratio))
    gen0 = terrain.cfg.terrain_generator
    types0 = getattr(terrain, "terrain_types", None)
    if promote_ratio_by_terrain and gen0 is not None and types0 is not None:
        names = list(gen0.sub_terrains.keys())
        for name, r in promote_ratio_by_terrain.items():
            if name in names:
                up_bar = torch.where(types0[env_ids] == names.index(name), torch.full_like(ratio, float(r)), up_bar)
    move_up = ~fell & tested & (ratio >= up_bar)
    move_down = fell | (tested & (ratio < demote_ratio))

    # First reset happens before any step: positions are spawn poses, not runs.
    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)

    terrain.update_env_origins(env_ids, move_up, move_down)

    levels = terrain.terrain_levels.float()
    n = max(int(env_ids.numel()), 1)
    out = {
        "mean": levels.mean(),
        "max": levels.max(),
        "promoted_frac": move_up.float().sum() / n,
        "demoted_frac": move_down.float().sum() / n,
    }
    # Per-column fall fraction of the episodes ending now (which terrain kills).
    gen = terrain.cfg.terrain_generator
    types = getattr(terrain, "terrain_types", None)
    if gen is not None and types is not None and env_ids.numel() > 0:
        t = types[env_ids]
        for i, name in enumerate(gen.sub_terrains.keys()):
            m = t == i
            if bool(m.any()):
                out[f"fall_frac/{name}"] = fell[m].float().mean()
    return out


def speed_from_tracking(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_min: float,
    x_max: float,
    x_reverse: float = 1.0,
    step: float = 0.1,
    promote_err: float = 0.15,
    demote_err: float = 0.35,
    max_fall_frac_up: float = 0.05,
    min_fall_frac_down: float = 0.15,
    min_count: int = 5000,
    min_episodes: int = 1,
    promote_abs_err: float = 0.0,
    exam_terrains: tuple[str, ...] | None = None,
    max_abs_err_up: float | None = None,
    max_abs_err_down: float | None = None,
    cooldown_steps: int = 480,
) -> dict[str, torch.Tensor]:
    """Fleet-wide forward speed cap gated on tracking AT the cap.

    The twist term accumulates, per episode, the forward error of steps whose
    command sits near the cap (``band_x_*``: |cmd_x| > max(0.75*cap, 0.5),
    probe envs excluded), using the simulator's TRUE velocity. Finished
    episodes are pooled into a window; once the window holds ``min_count``
    band steps it is judged on

        rel_err   = sum|cmd_x - v_x| / sum|cmd_x|     (relative, so the bar does
                                                       not tighten as cap grows)
        fall_frac = falls / episodes that spent time in the band

    Raise the cap by ``step`` if rel_err < promote_err and fall_frac <
    max_fall_frac_up; lower it if rel_err > demote_err or fall_frac >
    min_fall_frac_down; at most one change per ``cooldown_steps`` env steps.
    Reverse is capped at ``x_reverse`` (the dash is forward).

    A window is judged only once it also holds ``min_episodes`` finished
    episodes (a fall fraction over 15 episodes is noise). ``promote_abs_err``
    (m/s) also passes the error test when the MEAN absolute error is below it:
    exploration noise on the wheels is a roughly constant absolute error, which
    is a large relative error only at low caps. ``exam_terrains`` restricts
    the exam to envs spawned on those sub-terrain columns (e.g. flat + rough),
    so slope/obstacle falls are charged to the terrain curriculum, not speed.

    ``max_abs_err_up`` (m/s, None = off) additionally blocks a raise while the
    mean absolute at-cap error is at or above it; ``max_abs_err_down`` (m/s,
    None = off) lowers the cap while that error is above it, so a cap that
    has run past what the robot reaches comes back down.

    State lives on ``env._xt_speed_*`` so the runner checkpoints it.
    """
    term = env.command_manager.get_term(command_name)
    assert term is not None
    if exam_terrains and env_ids.numel() > 0:
        terrain = env.scene.terrain
        gen = terrain.cfg.terrain_generator if terrain is not None else None
        if gen is not None and getattr(terrain, "terrain_types", None) is not None:
            names = list(gen.sub_terrains.keys())
            keep_ids = [names.index(n) for n in exam_terrains if n in names]
            types = terrain.terrain_types[env_ids]
            mask = torch.zeros_like(types, dtype=torch.bool)
            for k in keep_ids:
                mask |= types == k
            env_ids = env_ids[mask]

    if not hasattr(env, "_xt_speed_cap_x"):
        env._xt_speed_cap_x = float(x_min)
        env._xt_speed_last_change = 0
        env._xt_speed_win_err = 0.0
        env._xt_speed_win_mag = 0.0
        env._xt_speed_win_cnt = 0.0
        env._xt_speed_win_eps = 0.0
        env._xt_speed_win_falls = 0.0
        env._xt_speed_rel_err = float("nan")
        env._xt_speed_abs_err = float("nan")
        env._xt_speed_fall_frac = float("nan")

    if env.common_step_counter > 0:
        cnt = term.metrics["band_x_cnt"][env_ids]
        in_band = cnt > 0
        fell = env.termination_manager.terminated[env_ids] & in_band
        # One host sync per curriculum call, not per term.
        sums = torch.stack((
            term.metrics["band_x_err"][env_ids].sum(),
            term.metrics["band_x_mag"][env_ids].sum(),
            cnt.sum(),
            in_band.float().sum(),
            fell.float().sum(),
        )).tolist()
        env._xt_speed_win_err += sums[0]
        env._xt_speed_win_mag += sums[1]
        env._xt_speed_win_cnt += sums[2]
        env._xt_speed_win_eps += sums[3]
        env._xt_speed_win_falls += sums[4]

    if env._xt_speed_win_cnt >= min_count and env._xt_speed_win_eps >= min_episodes:
        rel_err = env._xt_speed_win_err / max(env._xt_speed_win_mag, 1e-6)
        abs_err = env._xt_speed_win_err / max(env._xt_speed_win_cnt, 1.0)
        fall_frac = env._xt_speed_win_falls / max(env._xt_speed_win_eps, 1.0)
        env._xt_speed_rel_err = rel_err
        env._xt_speed_abs_err = abs_err
        env._xt_speed_fall_frac = fall_frac
        env._xt_speed_win_err = env._xt_speed_win_mag = env._xt_speed_win_cnt = 0.0
        env._xt_speed_win_eps = env._xt_speed_win_falls = 0.0
        if env.common_step_counter - env._xt_speed_last_change >= cooldown_steps:
            cap = env._xt_speed_cap_x
            err_ok = rel_err < promote_err or abs_err < promote_abs_err
            err_bad = rel_err > demote_err and abs_err > 2.0 * promote_abs_err
            # Optional absolute ceiling on raising: at high caps a small RELATIVE
            # error is still a large shortfall (15% at 4 m/s = 0.6 m/s).
            if max_abs_err_up is not None and abs_err >= max_abs_err_up:
                err_ok = False
            if max_abs_err_down is not None and abs_err > max_abs_err_down:
                err_bad = True
            if err_ok and fall_frac < max_fall_frac_up:
                cap += step
            elif err_bad or fall_frac > min_fall_frac_down:
                cap -= step
            cap = min(max(cap, x_min), x_max)
            if cap != env._xt_speed_cap_x:
                env._xt_speed_cap_x = cap
                env._xt_speed_last_change = env.common_step_counter

    cap = env._xt_speed_cap_x
    term.cfg.ranges.lin_vel_x = (-min(x_reverse, cap), cap)

    return {
        "speed_cap_x": torch.tensor(cap),
        "atcap_rel_err": torch.tensor(env._xt_speed_rel_err),
        "atcap_abs_err": torch.tensor(getattr(env, "_xt_speed_abs_err", float("nan"))),
        "atcap_fall_frac": torch.tensor(env._xt_speed_fall_frac),
    }


def column_speed_and_terrain_levels(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    target: float,
    column_fracs: dict[str, float],
    x_min: float = 0.5,
    x_reverse: float = 1.0,
    step: float = 0.1,
    promote_err: float = 0.10,
    demote_err: float = 0.20,
    promote_abs_err: float = 0.15,
    demote_abs_err: float = 0.30,
    max_fall_frac_up: float = 0.03,
    min_fall_frac_down: float = 0.10,
    min_count: int = 5000,
    min_episodes: int = 30,
    cooldown_steps: int | None = None,
    fall_terms: tuple[str, ...] = ("fell_over", "base_contact"),
    promote_ratio: float = 0.9,
    demote_ratio: float = 0.4,
    min_expected_m: float = 2.0,
    fixed_columns: tuple[str, ...] = ("flat",),
    promote_ratio_by_column: dict[str, float] | None = None,
    max_abs_err_up: float | None = None,
    max_abs_err_down: float | None = None,
    row_promote_cap_by_column: dict[str, float] | None = None,
    start_cap_by_column: dict[str, float] | None = None,
    demote_below_row_bar: bool = False,
    fall_frac_by_column: dict[str, tuple[float, float]] | None = None,
) -> dict[str, torch.Tensor]:
    """One forward speed cap per terrain column; rows promote once it is reached.

    Speed cap (per column). Each column has its own cap, judged on the
    episodes that end on that column, pooled over all its rows. The twist
    term accumulates the forward error of steps near the env's own cap
    (``band_x_*``, steady state only when ``band_settle_s`` > 0). Once a
    column's window holds ``min_count`` band steps and ``min_episodes``
    episodes:

        rel_err   = sum|cmd_x - v_x| / sum|cmd_x|
        abs_err   = sum|cmd_x - v_x| / band steps
        fall_frac = real falls / episodes commanded near the cap

    "Commanded near the cap" counts from the first band command, settle time
    included (``band_x_seen``), so a fall while accelerating to a new
    near-cap command is not dropped from the fall fraction.

    Raise by ``step`` if (rel_err < promote_err or abs_err < promote_abs_err)
    and fall_frac <= max_fall_frac_up; lower by ``step`` if (rel_err >
    demote_err and abs_err > demote_abs_err) or fall_frac >
    min_fall_frac_down; at most one change per ``cooldown_steps`` per column.
    Optional absolute bars: no raise unless abs_err < ``max_abs_err_up``, and
    lower whenever abs_err > ``max_abs_err_down`` (None = off). The relative
    test loosens with speed (10 % of 4 m/s is 0.4 m/s); these do not.
    ``cooldown_steps`` None means one episode (``env.max_episode_length``):
    an episode's numbers reach the window only when it ends, so a shorter
    cooldown judges a new cap on episodes run mostly under the old one.
    Windows judged during the cooldown are discarded. Real falls are the
    ``fall_terms`` terminations (simulator blow-ups do not count). The cap
    stays within ``[x_min, ceiling]`` with

        ceiling = target * column_fracs[column]

    ``fall_frac_by_column`` overrides ``(max_fall_frac_up,
    min_fall_frac_down)`` for the columns it names.

    (a phase raises ``target`` to raise every column at once). Reverse is
    limited to ``min(x_reverse, cap)``. A new run starts every cap at
    ``x_min``, or at ``start_cap_by_column[column]`` (m/s, kept within
    ``[x_min, ceiling]``) for the columns it names: a warm start from a policy
    already certified at a speed need not climb back to it at one ``step`` per
    episode. A resume restores the saved caps instead.

    Terrain rows (per env, at episode end, except ``fixed_columns``). With
    ``r`` = the fraction of the commanded displacement covered (as in
    :func:`terrain_levels_tracking`):

        up:   the column's cap is at its ceiling, no real fall, |E| >=
              min_expected_m and r >= promote_ratio
        down: a real fall, or |E| >= min_expected_m and r < demote_ratio

    ``promote_ratio_by_column`` overrides ``promote_ratio`` per column name,
    for columns where every obstacle costs a stall and a step, so 90 % of the
    commanded run is out of reach (e.g. box blocks).
    ``row_promote_cap_by_column`` (``{column name: m/s}``) lets that column's
    rows promote once its cap reaches the given speed instead of its ceiling
    (the lower of the two wins), so the cap can keep climbing to a ceiling the
    harder rows may never be trained at without freezing the rows below it. Passing the top row sends the env to a random row (mjlab). Envs on
    ``fixed_columns`` (flat: every row is the same) never move.

    ``demote_below_row_bar``: while a column's cap is below the cap its rows
    promote at (the ceiling, or ``row_promote_cap_by_column``), every env
    ending an episode on that column also moves down a row. Without it the
    rows climbed past what the cap could hold: falls on the hard rows
    lowered the cap, the cap below the bar stopped promotion but nothing
    brought the rows back, and the pooled fall fraction kept the cap down
    (run 2026-11-29_01-39-32: blocks cap at its 0.5 m/s floor on rows 4-6).
    The rows then settle where the falls let the cap hold the bar.

    Logged only (no gate): the forward error below the cap, per column, over
    the same window as the cap test: ``mid_rel_err`` (|cmd_x| from the low
    band's ceiling up to the high band) and ``lo_rel_err`` (the low band,
    0.15-0.5 m/s), each sum|cmd - v| / sum|cmd|.

    State lives on ``env._xt_speed_col_*`` (plain lists) so the runner
    checkpoints it.
    """
    terrain = env.scene.terrain
    assert terrain is not None and terrain.cfg.terrain_generator is not None
    term = env.command_manager.get_term(command_name)
    assert term is not None
    names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    ncol = len(names)
    unknown = sorted(set(column_fracs) - set(names))
    if unknown:
        raise ValueError(f"column_fracs names {unknown} not in sub_terrains {names}")
    ceil = [float(target) * float(column_fracs.get(n, 1.0)) for n in names]
    by_col = promote_ratio_by_column or {}
    unknown = sorted(set(by_col) - set(names))
    if unknown:
        raise ValueError(f"promote_ratio_by_column names {unknown} not in sub_terrains {names}")
    promote_at = torch.tensor(
        [float(by_col.get(n, promote_ratio)) for n in names], device=env_ids.device
    )
    row_cap = row_promote_cap_by_column or {}
    unknown = sorted(set(row_cap) - set(names))
    if unknown:
        raise ValueError(f"row_promote_cap_by_column names {unknown} not in sub_terrains {names}")
    row_bar = [min(c, float(row_cap.get(n, c))) for n, c in zip(names, ceil)]
    floor = [min(float(x_min), c) for c in ceil]
    start_cap = start_cap_by_column or {}
    unknown = sorted(set(start_cap) - set(names))
    if unknown:
        raise ValueError(f"start_cap_by_column names {unknown} not in sub_terrains {names}")
    fall_gate = fall_frac_by_column or {}
    unknown = sorted(set(fall_gate) - set(names))
    if unknown:
        raise ValueError(f"fall_frac_by_column names {unknown} not in sub_terrains {names}")
    gate = [tuple(float(x) for x in fall_gate.get(n, (max_fall_frac_up, min_fall_frac_down))) for n in names]
    cooldown = env.max_episode_length if cooldown_steps is None else int(cooldown_steps)

    if not hasattr(env, "_xt_speed_col_cap"):
        env._xt_speed_col_cap = [
            min(max(float(start_cap.get(n, f)), f), c) for n, f, c in zip(names, floor, ceil)
        ]
        env._xt_speed_col_last_change = [0] * ncol
        env._xt_speed_col_win = [[0.0] * 5 for _ in range(ncol)]
        env._xt_speed_col_stats = [[float("nan")] * 3 for _ in range(ncol)]
    if not hasattr(env, "_xt_speed_col_below_win"):
        # Below-cap windows (mid err, mag, lo err, mag) and their last stats
        # (mid rel_err, lo rel_err); separate so older checkpoints still resume.
        env._xt_speed_col_below_win = [[0.0] * 4 for _ in range(ncol)]
        env._xt_speed_col_below_stats = [[float("nan")] * 2 for _ in range(ncol)]

    types = terrain.terrain_types[env_ids].long()
    fell = torch.zeros(env_ids.numel(), dtype=torch.bool, device=env_ids.device)
    for name in fall_terms:
        if name in env.termination_manager.active_terms:
            fell |= env.termination_manager.get_term(name)[env_ids]

    started = env.common_step_counter > 0

    # ---------------- terrain rows (uses the caps before this update) -------
    robot = env.scene["robot"]
    actual = robot.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    expected = torch.stack(
        (term.metrics["expected_net_dx"][env_ids], term.metrics["expected_net_dy"][env_ids]),
        dim=1,
    )
    exp_norm = torch.norm(expected, dim=1)
    ratio = (actual * expected).sum(dim=1) / exp_norm.clamp(min=1e-6) ** 2
    tested = exp_norm >= min_expected_m
    at_ceil = torch.tensor(
        [env._xt_speed_col_cap[i] >= row_bar[i] - 1e-6 for i in range(ncol)],
        device=env_ids.device,
    )
    movable = torch.ones(ncol, dtype=torch.bool, device=env_ids.device)
    for name in fixed_columns:
        if name in names:
            movable[names.index(name)] = False
    move_up = at_ceil[types] & ~fell & tested & (ratio >= promote_at[types])
    move_down = fell | (tested & (ratio < demote_ratio))
    if demote_below_row_bar:
        move_down |= ~at_ceil[types]
    move_up &= movable[types] & started
    move_down &= movable[types] & started
    terrain.update_env_origins(env_ids, move_up, move_down)

    # ---------------- speed caps ----------------
    if started and env_ids.numel() > 0:
        cnt = term.metrics["band_x_cnt"][env_ids]
        in_band = term.metrics["band_x_seen"][env_ids] > 0
        per_env = torch.stack((
            term.metrics["band_x_err"][env_ids],
            term.metrics["band_x_mag"][env_ids],
            cnt,
            in_band.float(),
            (fell & in_band).float(),
        ), dim=1)
        sums = torch.zeros(ncol, 5, device=per_env.device)
        sums.index_add_(0, types, per_env)
        below = torch.stack((
            term.metrics["mid_x_err"][env_ids],
            term.metrics["mid_x_mag"][env_ids],
            term.metrics["lo_x_err"][env_ids],
            term.metrics["lo_x_mag"][env_ids],
        ), dim=1)
        below_sums = torch.zeros(ncol, 4, device=below.device)
        below_sums.index_add_(0, types, below)
        for i, (row, brow) in enumerate(zip(sums.tolist(), below_sums.tolist())):  # one host sync
            win = env._xt_speed_col_win[i]
            for k in range(5):
                win[k] += row[k]
            bwin = env._xt_speed_col_below_win[i]
            for k in range(4):
                bwin[k] += brow[k]

    for i in range(ncol):
        win = env._xt_speed_col_win[i]
        err, mag, cnt_i, eps, falls = win
        if cnt_i < min_count or eps < min_episodes:
            continue
        rel_err = err / max(mag, 1e-6)
        abs_err = err / max(cnt_i, 1.0)
        fall_frac = falls / max(eps, 1.0)
        env._xt_speed_col_stats[i] = [rel_err, abs_err, fall_frac]
        env._xt_speed_col_win[i] = [0.0] * 5
        mid_err, mid_mag, lo_err, lo_mag = env._xt_speed_col_below_win[i]
        env._xt_speed_col_below_stats[i] = [
            mid_err / mid_mag if mid_mag > 0.0 else float("nan"),
            lo_err / lo_mag if lo_mag > 0.0 else float("nan"),
        ]
        env._xt_speed_col_below_win[i] = [0.0] * 4
        if env.common_step_counter - env._xt_speed_col_last_change[i] < cooldown:
            continue
        cap = env._xt_speed_col_cap[i]
        err_ok = rel_err < promote_err or abs_err < promote_abs_err
        err_bad = rel_err > demote_err and abs_err > demote_abs_err
        if max_abs_err_up is not None:
            err_ok = err_ok and abs_err < max_abs_err_up
        if max_abs_err_down is not None:
            err_bad = err_bad or abs_err > max_abs_err_down
        fall_up, fall_down = gate[i]
        if err_ok and fall_frac <= fall_up:
            cap += step
        elif err_bad or fall_frac > fall_down:
            cap -= step
        cap = min(max(cap, floor[i]), ceil[i])
        if abs(cap - env._xt_speed_col_cap[i]) > 1e-9:
            env._xt_speed_col_cap[i] = cap
            env._xt_speed_col_last_change[i] = env.common_step_counter

    # A phase can lower the target below a stored cap.
    env._xt_speed_col_cap = [
        min(max(c, floor[i]), ceil[i]) for i, c in enumerate(env._xt_speed_col_cap)
    ]

    caps = env._xt_speed_col_cap
    term.column_cap_x = torch.tensor(caps, dtype=torch.float32, device=env.device)
    term.column_x_reverse = float(x_reverse)
    top = max(caps)
    term.cfg.ranges.lin_vel_x = (-min(float(x_reverse), top), top)

    levels = terrain.terrain_levels.float()
    all_types = terrain.terrain_types
    out: dict[str, torch.Tensor] = {}
    n = max(int(env_ids.numel()), 1)
    out["promoted_frac"] = move_up.float().sum() / n
    out["demoted_frac"] = move_down.float().sum() / n
    for i, name in enumerate(names):
        rel_err, abs_err, fall_frac = env._xt_speed_col_stats[i]
        out[f"cap/{name}"] = torch.tensor(caps[i])
        out[f"ceiling/{name}"] = torch.tensor(ceil[i])
        out[f"rel_err/{name}"] = torch.tensor(rel_err)
        out[f"abs_err/{name}"] = torch.tensor(abs_err)
        out[f"fall_frac/{name}"] = torch.tensor(fall_frac)
        mid_rel, lo_rel = env._xt_speed_col_below_stats[i]
        out[f"mid_rel_err/{name}"] = torch.tensor(mid_rel)
        out[f"lo_rel_err/{name}"] = torch.tensor(lo_rel)
        m = all_types == i
        if bool(m.any()):
            out[f"level_mean/{name}"] = levels[m].mean()
            out[f"level_max/{name}"] = levels[m].max()
    return out


def payload_fall_split(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    fall_terms: tuple[str, ...] = ("fell_over", "base_contact", "self_collision"),
    min_episodes: int = 200,
) -> dict[str, torch.Tensor]:
    """Fall fraction per terrain column, split into the edge-payload envs
    (``env._xt_payload_edge``, set by
    :func:`~..domain_randomization.payload_on_top`'s ``edge_frac``) and the
    rest. Logging only; changes nothing.

    Counts every episode that ends (time-outs included) and the ``fall_terms``
    terminations among them, per column and group; a group's fraction is
    published once its window holds ``min_episodes`` episodes, then the
    window restarts. Runs before the reset events redraw the payload, so an
    episode is counted with the payload it ran with. Logged as
    ``Curriculum/<term>/edge/<column>`` and ``.../other/<column>``.
    """
    terrain = env.scene.terrain
    assert terrain is not None and terrain.cfg.terrain_generator is not None
    names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    edge_all = getattr(env, "_xt_payload_edge", None)
    if not hasattr(env, "_xt_payload_fall_win"):
        # [column][group: 0 edge, 1 other] -> [episodes, falls]; last fractions
        env._xt_payload_fall_win = [[[0.0, 0.0], [0.0, 0.0]] for _ in names]
        env._xt_payload_fall_stats = [[float("nan"), float("nan")] for _ in names]
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        fell = torch.zeros(env_ids.numel(), dtype=torch.bool, device=env_ids.device)
        for name in fall_terms:
            if name in env.termination_manager.active_terms:
                fell |= env.termination_manager.get_term(name)[env_ids]
        edge = (
            edge_all[env_ids] if edge_all is not None
            else torch.zeros_like(fell)
        )
        types = terrain.terrain_types[env_ids].long()
        for i in range(len(names)):
            col = types == i
            for g, sel in enumerate((col & edge, col & ~edge)):
                win = env._xt_payload_fall_win[i][g]
                win[0] += float(sel.sum())
                win[1] += float((sel & fell).sum())
                if win[0] >= min_episodes:
                    env._xt_payload_fall_stats[i][g] = win[1] / win[0]
                    env._xt_payload_fall_win[i][g] = [0.0, 0.0]
    out: dict[str, torch.Tensor] = {}
    for i, name in enumerate(names):
        out[f"edge/{name}"] = torch.tensor(env._xt_payload_fall_stats[i][0])
        out[f"other/{name}"] = torch.tensor(env._xt_payload_fall_stats[i][1])
    return out


def payload_envelope(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    event_name: str,
    start: float = 0.5,
    ramp_steps: int = 19200,
    hold_steps: int = 0,
) -> dict[str, torch.Tensor]:
    """Ramp a :func:`~..domain_randomization.payload_on_top` event's
    ``envelope`` from ``start`` to 1 linearly over ``ramp_steps`` env steps
    (``env.common_step_counter``; 24 per iteration at the default rollout).
    With ``hold_steps`` > 0 the envelope is 0 (no payload) for the first
    ``hold_steps`` env steps and the ramp starts after them.

    Writes the event term's params in place, so the next draw uses it. A
    warm start restarts at ``start``; ``--resume`` restores the step counter
    and so the envelope.
    """
    del env_ids  # fleet-wide
    step = float(env.common_step_counter)
    if step < hold_steps:
        envelope = 0.0
    else:
        frac = min((step - hold_steps) / max(ramp_steps, 1), 1.0)
        envelope = start + (1.0 - start) * frac
    env.event_manager.get_term_cfg(event_name).params["envelope"] = envelope
    return {"envelope": torch.tensor(envelope)}


def event_range_floor_schedule(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    event_name: str,
    start_floor: float,
    end_floor: float,
    start_step: int = 0,
    end_step: int = 19200,
) -> dict[str, torch.Tensor]:
    """Move the LOWER bound of an event's ``ranges`` = (lo, hi) linearly from
    ``start_floor`` to ``end_floor`` between env steps ``start_step`` and
    ``end_step`` (``env.common_step_counter``; 24 per iteration at the
    default rollout). The upper bound is kept.

    E.g. wheel friction (``dr.geom_friction`` in reset mode): start where a
    locked-wheel gait can push off, end at the slippery floor once it walks.
    Writes the event term's params in place, so the next draw uses it. A warm
    start restarts at ``start_floor``; ``--resume`` restores the step counter
    and so the floor.
    """
    del env_ids  # fleet-wide
    span = max(int(end_step) - int(start_step), 1)
    frac = min(max((float(env.common_step_counter) - start_step) / span, 0.0), 1.0)
    floor = float(start_floor) + (float(end_floor) - float(start_floor)) * frac
    params = env.event_manager.get_term_cfg(event_name).params
    hi = float(params["ranges"][1])
    params["ranges"] = (min(floor, hi), hi)
    return {"floor": torch.tensor(floor)}


def event_range_ramp(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    event_name: str,
    param_name: str,
    full_range: tuple[float, float],
    start_step: int = 0,
    end_step: int = 19200,
    start_range: tuple[float, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Move an event's ``params[param_name]`` = (lo, hi) linearly from
    ``start_range`` (default (0, 0)) to ``full_range`` between env steps
    ``start_step`` and ``end_step`` (``env.common_step_counter``; 24 per
    iteration at the default rollout). Both bounds move; before
    ``start_step`` the range is ``start_range``.

    E.g. push force (``horizontal_push_impulse``, which reads
    ``force_magnitude`` on every call): no pushes while a locked-wheel robot
    learns to step, full pushes once it walks. Or a soft wheel lock
    (``dr.joint_friction`` in reset mode): frictionloss (14, 14) -> (3, 3).
    Writes the event term's params in place, so the next draw uses it. A warm
    start restarts at ``start_range``; ``--resume`` restores the step counter
    and so the value. If no event is named ``event_name`` (a later phase
    removed it), nothing happens.
    """
    del env_ids  # fleet-wide
    if not any(event_name in names for names in env.event_manager.active_terms.values()):
        return {}
    span = max(int(end_step) - int(start_step), 1)
    frac = min(max((float(env.common_step_counter) - start_step) / span, 0.0), 1.0)
    lo1, hi1 = (float(v) for v in full_range)
    lo0, hi0 = (0.0, 0.0) if start_range is None else (float(v) for v in start_range)
    lo, hi = lo0 + (lo1 - lo0) * frac, hi0 + (hi1 - hi0) * frac
    env.event_manager.get_term_cfg(event_name).params[param_name] = (lo, hi)
    return {"scale": torch.tensor(frac), "lo": torch.tensor(lo), "hi": torch.tensor(hi)}


def reward_weight_ramp(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    term_name: str,
    start_weight: float,
    end_weight: float,
    start_step: int = 0,
    end_step: int = 19200,
) -> dict[str, torch.Tensor]:
    """Move a reward term's weight linearly from ``start_weight`` to
    ``end_weight`` between env steps ``start_step`` and ``end_step``
    (``env.common_step_counter``; 24 per iteration at the default rollout),
    fleet-wide. The reward manager reads the weight every step, so the next
    step uses it.

    E.g. strict penalties (contact slip, heading hold) that would price the
    first clumsy steps of a from-scratch gait: light while it learns to step,
    full by the end of the soft-lock ramp. A warm start restarts at
    ``start_weight``; ``--resume`` restores the step counter and so the
    weight. If no reward term is named ``term_name``, nothing happens.
    """
    del env_ids  # fleet-wide
    if term_name not in env.reward_manager.active_terms:
        return {}
    span = max(int(end_step) - int(start_step), 1)
    frac = min(max((float(env.common_step_counter) - start_step) / span, 0.0), 1.0)
    weight = float(start_weight) + (float(end_weight) - float(start_weight)) * frac
    env.reward_manager.get_term_cfg(term_name).weight = weight
    return {"weight": torch.tensor(weight)}
