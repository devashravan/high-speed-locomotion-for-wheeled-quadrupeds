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
    min_cap_by_column: dict[str, float] | None = None,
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

    (a phase raises ``target`` to raise every column at once). Reverse is
    limited to ``min(x_reverse, cap)``. A new run starts every cap at
    ``x_min``, or at ``start_cap_by_column[column]`` (m/s, kept within
    ``[x_min, ceiling]``) for the columns it names: a warm start from a policy
    already certified at a speed need not climb back to it at one ``step`` per
    episode. A resume restores the saved caps instead.
    ``min_cap_by_column`` (m/s, None = off) raises the floor ``x_min`` of the
    columns it names, so neither error nor falls can demote that column's
    cap below it (a warm start's transient cannot walk a certified cap down).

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
    min_cap = min_cap_by_column or {}
    unknown = sorted(set(min_cap) - set(names))
    if unknown:
        raise ValueError(f"min_cap_by_column names {unknown} not in sub_terrains {names}")
    floor = [min(max(float(x_min), float(min_cap.get(n, x_min))), c) for n, c in zip(names, ceil)]
    start_cap = start_cap_by_column or {}
    unknown = sorted(set(start_cap) - set(names))
    if unknown:
        raise ValueError(f"start_cap_by_column names {unknown} not in sub_terrains {names}")
    cooldown = env.max_episode_length if cooldown_steps is None else int(cooldown_steps)

    if not hasattr(env, "_xt_speed_col_cap"):
        env._xt_speed_col_cap = [
            min(max(float(start_cap.get(n, f)), f), c) for n, f, c in zip(names, floor, ceil)
        ]
        env._xt_speed_col_last_change = [0] * ncol
        env._xt_speed_col_win = [[0.0] * 5 for _ in range(ncol)]
        env._xt_speed_col_stats = [[float("nan")] * 3 for _ in range(ncol)]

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
        for i, row in enumerate(sums.tolist()):  # one host sync
            win = env._xt_speed_col_win[i]
            for k in range(5):
                win[k] += row[k]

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
        if env.common_step_counter - env._xt_speed_col_last_change[i] < cooldown:
            continue
        cap = env._xt_speed_col_cap[i]
        err_ok = rel_err < promote_err or abs_err < promote_abs_err
        err_bad = rel_err > demote_err and abs_err > demote_abs_err
        if max_abs_err_up is not None:
            err_ok = err_ok and abs_err < max_abs_err_up
        if max_abs_err_down is not None:
            err_bad = err_bad or abs_err > max_abs_err_down
        if err_ok and fall_frac <= max_fall_frac_up:
            cap += step
        elif err_bad or fall_frac > min_fall_frac_down:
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
        m = all_types == i
        if bool(m.any()):
            out[f"level_mean/{name}"] = levels[m].mean()
            out[f"level_max/{name}"] = levels[m].max()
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
) -> dict[str, torch.Tensor]:
    """Scale an event's ``params[param_name]`` = (lo, hi) from 0 to
    ``full_range`` linearly between env steps ``start_step`` and ``end_step``
    (``env.common_step_counter``; 24 per iteration at the default rollout).
    Both bounds are scaled, so the range is (0, 0) before ``start_step``.

    E.g. push force (``horizontal_push_impulse``, which reads
    ``force_magnitude`` on every call): no pushes while a locked-wheel robot
    learns to step, full pushes once it walks. Writes the event term's params
    in place, so the next draw uses it. A warm start restarts at 0;
    ``--resume`` restores the step counter and so the scale.
    """
    del env_ids  # fleet-wide
    span = max(int(end_step) - int(start_step), 1)
    frac = min(max((float(env.common_step_counter) - start_step) / span, 0.0), 1.0)
    lo, hi = (float(v) for v in full_range)
    env.event_manager.get_term_cfg(event_name).params[param_name] = (lo * frac, hi * frac)
    return {"scale": torch.tensor(frac)}


def row_speed_and_terrain_levels(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    row_cap_by_column: dict[str, tuple[float, float]],
    row_promote_err: float = 0.12,
    row_min_band_steps: int = 50,
    row_bands: int = 4,
    row_band_min_episodes: int = 40,
    start_level_by_column: dict[str, int] | None = None,
    row_max_fall_up: float | None = None,
    row_fall_down: float | None = None,
    row_fall_min_episodes: int = 20,
    **column_params,
) -> dict[str, torch.Tensor]:
    """Speed and terrain level rising together: one forward cap per TILE.

    Columns named in ``row_cap_by_column`` (``{name: (cap at row 0, cap at
    the top row)}``) get a cap per row, linear in the row:

        cap(row) = lo + (hi - lo) * row / (num_rows - 1)

    so a tile's difficulty and its commanded speed rise together. Each env
    draws its commands with its own tile's cap (the twist term's
    ``column_cap_x`` becomes ``[num_cols, num_rows]``) and is judged on its own
    episode, never on a pool of rows:

        up:   no real fall, |E| >= min_expected_m, covered >= promote_ratio
              (per column, ``promote_ratio_by_column``) of the commanded
              displacement, and at least ``row_min_band_steps`` steady steps
              commanded near its tile's cap with a relative error <=
              ``row_promote_err`` there (so an episode of slow commands cannot
              promote)
        down: a real fall, or |E| >= min_expected_m and covered < demote_ratio

    A row that cannot be held at its speed is simply where the env stays; the
    top row's cap is the end of the ramp.

    Every other column (flat) keeps :func:`column_speed_and_terrain_levels`'
    error-driven cap (``column_params`` are its arguments; every column is
    passed to it as fixed, so it moves no rows). Its pooled
    ``rel_err/abs_err/fall_frac`` of the ramp columns are still logged, and
    per row band (``row_bands`` equal groups of rows) this term logs
    ``rowband<b>/rel_err/<name>`` and ``rowband<b>/fall_frac/<name>`` over
    windows of ``row_band_min_episodes`` episodes, plus ``cap_mean/<name>``
    (mean cap of the envs on that column): the speed actually trained per
    difficulty, which a pooled number hides. State lives on
    ``env._xt_speed_row_*`` (checkpointed with the column state).

    ``start_level_by_column`` (``{name: row}``, None = off): on a new run's
    first call, every env on that column is put on that row (clipped to the
    grid), so a warm start from a policy that already held those rows does not
    re-climb from row 0. A resume restores ``_xt_speed_row_*`` and skips it.

    Fall limits per row (None = off). Each (column, row) keeps the real falls
    of the episodes that ended on it; once ``row_fall_min_episodes`` have
    ended there, its fall fraction is updated and the window restarts.

        ``row_max_fall_up``: an env may move up only if its row's fall
            fraction and the next row's are both <= this (a row with no
            measurement yet counts as safe). Without it, "no fall this
            episode" promotes until falls and promotions balance, which on
            the obstacle columns settled at 25-48 % falls (B1) and climbed
            past 30 % within 100 iterations (B1b).
        ``row_fall_down``: an env ending an episode on a row whose fall
            fraction is above this moves down, fall or not, so a fleet that
            has climbed into a dangerous row is walked back out of it.
    """
    terrain = env.scene.terrain
    assert terrain is not None and terrain.cfg.terrain_generator is not None
    term = env.command_manager.get_term(command_name)
    assert term is not None
    names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    unknown = sorted(set(row_cap_by_column) - set(names))
    if unknown:
        raise ValueError(f"row_cap_by_column names {unknown} not in sub_terrains {names}")
    fixed = tuple(column_params.pop("fixed_columns", ("flat",)))
    clash = sorted(set(row_cap_by_column) & set(fixed))
    if clash:
        raise ValueError(f"row_cap_by_column names {clash} are fixed columns (rows never move)")
    start_rows = start_level_by_column or {}
    unknown = sorted(set(start_rows) - set(row_cap_by_column))
    if unknown:
        raise ValueError(f"start_level_by_column names {unknown} are not row_cap_by_column columns")
    if start_rows and not hasattr(env, "_xt_speed_row_win"):  # new run, first call
        top_row = int(terrain.terrain_origins.shape[0]) - 1
        for name, row in start_rows.items():
            on_col = terrain.terrain_types == names.index(name)
            terrain.terrain_levels[on_col] = min(max(int(row), 0), top_row)
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]

    # ---------------- per-column caps (flat), no row moves ----------------
    out = column_speed_and_terrain_levels(
        env, env_ids, command_name, fixed_columns=tuple(names), **column_params
    )

    nrow = int(terrain.terrain_origins.shape[0])
    ramp = torch.zeros(len(names), dtype=torch.bool, device=env.device)
    for name in row_cap_by_column:
        ramp[names.index(name)] = True

    # ---------------- terrain rows of the ramp columns ----------------
    types = terrain.terrain_types[env_ids].long()
    fall_terms = column_params.get("fall_terms", ("fell_over", "base_contact"))
    fell = torch.zeros(env_ids.numel(), dtype=torch.bool, device=env.device)
    for name in fall_terms:
        if name in env.termination_manager.active_terms:
            fell |= env.termination_manager.get_term(name)[env_ids]
    robot = env.scene["robot"]
    actual = robot.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    expected = torch.stack(
        (term.metrics["expected_net_dx"][env_ids], term.metrics["expected_net_dy"][env_ids]), dim=1
    )
    exp_norm = torch.norm(expected, dim=1)
    ratio = (actual * expected).sum(dim=1) / exp_norm.clamp(min=1e-6) ** 2
    tested = exp_norm >= float(column_params.get("min_expected_m", 2.0))
    by_col = column_params.get("promote_ratio_by_column") or {}
    promote_at = torch.tensor(
        [float(by_col.get(n, column_params.get("promote_ratio", 0.9))) for n in names], device=env.device
    )
    band_cnt = term.metrics["band_x_cnt"][env_ids]
    band_err = term.metrics["band_x_err"][env_ids]
    band_rel = band_err / term.metrics["band_x_mag"][env_ids].clamp(min=1e-6)
    at_speed = (band_cnt >= float(row_min_band_steps)) & (band_rel <= float(row_promote_err))
    started = env.common_step_counter > 0
    on_ramp = ramp[types] & started
    move_up = on_ramp & ~fell & tested & (ratio >= promote_at[types]) & at_speed
    move_down = on_ramp & (fell | (tested & (ratio < float(column_params.get("demote_ratio", 0.4)))))
    levels_before = terrain.terrain_levels[env_ids].clone()

    # ---------------- per-row fall limits ----------------
    if row_max_fall_up is not None or row_fall_down is not None:
        if not hasattr(env, "_xt_speed_rowfall_win"):
            env._xt_speed_rowfall_win = [[[0.0, 0.0] for _ in range(nrow)] for _ in names]
            env._xt_speed_rowfall_frac = [[float("nan")] * nrow for _ in names]
        if started and env_ids.numel() > 0:
            key = types * nrow + levels_before.long()
            per = torch.zeros(len(names) * nrow, 2, device=env.device)
            per.index_add_(0, key, torch.stack((torch.ones_like(ratio), fell.float()), dim=1))
            for idx, (eps, nf) in enumerate(per.tolist()):  # one host sync
                if eps > 0:
                    win = env._xt_speed_rowfall_win[idx // nrow][idx % nrow]
                    win[0] += eps
                    win[1] += nf
                    if win[0] >= int(row_fall_min_episodes):
                        env._xt_speed_rowfall_frac[idx // nrow][idx % nrow] = win[1] / win[0]
                        env._xt_speed_rowfall_win[idx // nrow][idx % nrow] = [0.0, 0.0]
        frac = torch.tensor(env._xt_speed_rowfall_frac, dtype=torch.float32, device=env.device)  # [cols, rows]
        lv = levels_before.long()
        here = frac[types, lv]
        nxt = frac[types, (lv + 1).clamp(max=nrow - 1)]
        if row_max_fall_up is not None:
            ok_here = torch.isnan(here) | (here <= float(row_max_fall_up))
            ok_next = torch.isnan(nxt) | (nxt <= float(row_max_fall_up))
            move_up &= ok_here & ok_next
        if row_fall_down is not None:
            risky = ~torch.isnan(here) & (here > float(row_fall_down))
            move_down |= on_ramp & risky
            move_up &= ~risky
    terrain.update_env_origins(env_ids, move_up, move_down)

    # ---------------- per-row-band windows (judged on the row played) -------
    nb = max(1, min(int(row_bands), nrow))
    if not hasattr(env, "_xt_speed_row_win"):
        env._xt_speed_row_win = [[[0.0] * 5 for _ in range(nb)] for _ in names]
        env._xt_speed_row_stats = [[[float("nan")] * 2 for _ in range(nb)] for _ in names]
    if started and env_ids.numel() > 0:
        band = (levels_before.long() * nb // nrow).clamp(max=nb - 1)
        in_band = term.metrics["band_x_seen"][env_ids] > 0
        per_env = torch.stack(
            (band_err, term.metrics["band_x_mag"][env_ids], band_cnt,
             in_band.float(), (fell & in_band).float()), dim=1)
        key = types * nb + band
        sums = torch.zeros(len(names) * nb, 5, device=env.device)
        sums.index_add_(0, key, per_env)
        for idx, row in enumerate(sums.tolist()):  # one host sync
            if not ramp[idx // nb]:
                continue
            win = env._xt_speed_row_win[idx // nb][idx % nb]
            for k in range(5):
                win[k] += row[k]
    for i, name in enumerate(names):
        if not ramp[i]:
            continue
        for b in range(nb):
            err, mag, _cnt, eps, falls = env._xt_speed_row_win[i][b]
            if eps >= int(row_band_min_episodes):
                env._xt_speed_row_stats[i][b] = [err / max(mag, 1e-6), falls / max(eps, 1.0)]
                env._xt_speed_row_win[i][b] = [0.0] * 5

    # ---------------- cap table [num_cols, num_rows] ----------------
    caps = torch.tensor(env._xt_speed_col_cap, dtype=torch.float32, device=env.device)
    table = caps.unsqueeze(1).repeat(1, nrow)
    frac = torch.arange(nrow, device=env.device, dtype=torch.float32) / max(nrow - 1, 1)
    for name, (lo, hi) in row_cap_by_column.items():
        table[names.index(name)] = float(lo) + (float(hi) - float(lo)) * frac
    term.column_cap_x = table
    top = float(table.max())
    term.cfg.ranges.lin_vel_x = (-min(float(column_params.get("x_reverse", 1.0)), top), top)

    # ---------------- logs ----------------
    all_types = terrain.terrain_types
    levels = terrain.terrain_levels
    n = max(int(env_ids.numel()), 1)
    out["promoted_frac"] = move_up.float().sum() / n
    out["demoted_frac"] = move_down.float().sum() / n
    for i, name in enumerate(names):
        if not ramp[i]:
            continue
        out.pop(f"cap/{name}", None)
        out.pop(f"ceiling/{name}", None)
        m = all_types == i
        if bool(m.any()):
            out[f"level_mean/{name}"] = levels[m].float().mean()
            out[f"level_max/{name}"] = levels[m].float().max()
            out[f"cap_mean/{name}"] = table[i, levels[m].long()].mean()
        for b in range(nb):
            rel, ff = env._xt_speed_row_stats[i][b]
            out[f"rowband{b}/rel_err/{name}"] = torch.tensor(rel)
            out[f"rowband{b}/fall_frac/{name}"] = torch.tensor(ff)
    return out


def turn_ladder_level(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    v_min: float = 2.5,
    v_max: float = 6.0,
    step: float = 0.25,
    up_rel_err: float = 0.3,
    down_rel_err: float = 0.5,
    min_count: int = 20000,
    cooldown_steps: int = 480,
) -> dict[str, torch.Tensor]:
    """Turn-ladder speed of the twist term's turn-ladder lane
    (``rel_turn_ladder_envs``), gated on the lane's yaw tracking.

    Finished episodes add their ``ladder_*`` metrics (lane steps after the
    settle window) to a window; once it holds ``min_count`` steps it is judged
    on ``rel_err = sum|cmd_wz - w_z| / sum|cmd_wz|``: raise the ladder speed
    by ``step`` below ``up_rel_err``, lower it above ``down_rel_err``, at most
    one change per ``cooldown_steps`` env steps, within ``[v_min, v_max]``.
    Only the commanded forward speed paired with the hard turns moves; the
    forward speed actually driven in them is the policy's choice (logged as
    ``ladder_vx``). State lives on ``env._xt_ladder_*``; a warm start or a
    resume restarts at the command's ``turn_ladder_v_start``."""
    term = env.command_manager.get_term(command_name)
    assert term is not None
    if not hasattr(env, "_xt_ladder_win"):
        env._xt_ladder_win = [0.0, 0.0, 0.0, 0.0]  # err, mag, vx, cnt
        env._xt_ladder_last_change = 0
        env._xt_ladder_rel_err = float("nan")
        env._xt_ladder_vx = float("nan")
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        sums = torch.stack([term.metrics[k][env_ids].sum() for k in
                            ("ladder_yaw_err", "ladder_yaw_mag", "ladder_vx_sum", "ladder_cnt")]).tolist()
        env._xt_ladder_win = [a + b for a, b in zip(env._xt_ladder_win, sums)]
    err, mag, vx, cnt = env._xt_ladder_win
    if cnt >= min_count:
        rel = err / max(mag, 1e-6)
        env._xt_ladder_rel_err = rel
        env._xt_ladder_vx = vx / cnt
        env._xt_ladder_win = [0.0, 0.0, 0.0, 0.0]
        if env.common_step_counter - env._xt_ladder_last_change >= cooldown_steps:
            v = term.turn_ladder_v
            if rel < up_rel_err:
                v += step
            elif rel > down_rel_err:
                v -= step
            v = min(max(v, v_min), v_max)
            if v != term.turn_ladder_v:
                term.turn_ladder_v = v
                env._xt_ladder_last_change = env.common_step_counter
    return {
        "ladder_v": torch.tensor(term.turn_ladder_v),
        "ladder_rel_err": torch.tensor(env._xt_ladder_rel_err),
        "ladder_vx": torch.tensor(env._xt_ladder_vx),
    }
