"""Speed curriculum keyed on terrain difficulty."""

from __future__ import annotations

import math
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


def tile_at(env: "ManagerBasedRlEnv", xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(row, col, on_grid)`` of the curriculum tile under world points ``xy`` [N, 2].

    mjlab lays row ``r`` / column ``c`` at corner
    ``(r * sx - R * sx / 2, c * sy - C * sy / 2)`` (grid centred on the world
    origin, rows along x = difficulty, columns along y = sub-terrain);
    ``on_grid`` is False on the border. Row / col are clamped into range, so
    read them only where ``on_grid``.
    """
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    n_rows, n_cols = terrain.terrain_origins.shape[:2]
    sx, sy = float(gen.size[0]), float(gen.size[1])
    r = torch.floor((xy[:, 0] + n_rows * sx * 0.5) / sx).long()
    c = torch.floor((xy[:, 1] + n_cols * sy * 0.5) / sy).long()
    on = (r >= 0) & (r < n_rows) & (c >= 0) & (c < n_cols)
    return r.clamp(0, n_rows - 1), c.clamp(0, n_cols - 1), on


def _end_tile(env: "ManagerBasedRlEnv", env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tile under each resetting env's base. Curricula run before ``sim.reset``,
    so this is where the episode ended (where a fall happened)."""
    return tile_at(env, env.scene["robot"].data.root_link_pos_w[env_ids, :2])


def _fell_on_columns(
    env: "ManagerBasedRlEnv", env_ids: torch.Tensor, fell: torch.Tensor, cols: torch.Tensor | None
) -> torch.Tensor:
    """``fell`` kept only where the episode ended on the grid in an allowed column:
    ``cols`` [K] (any of them), or the env's own spawn column when None."""
    terrain = env.scene.terrain
    if getattr(terrain, "terrain_origins", None) is None or env_ids.numel() == 0:
        return fell
    _r, c, on = _end_tile(env, env_ids)
    if cols is None:
        ok = c == terrain.terrain_types[env_ids].long()
    else:
        ok = torch.isin(c, cols.to(c.device))
    return fell & on & ok


def _column_ids(env: "ManagerBasedRlEnv", names: tuple[str, ...] | None) -> torch.Tensor | None:
    """Column indices of the named sub-terrains (None when no names are given)."""
    if not names:
        return None
    gen = env.scene.terrain.cfg.terrain_generator
    cols = list(gen.sub_terrains.keys())
    return torch.tensor([cols.index(n) for n in names if n in cols], dtype=torch.long)


def _self_collided(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, term_name: str) -> torch.Tensor:
    """Which of the finishing episodes ``env_ids`` had a self-contact.

    Read from the episode sum of the reward term ``term_name`` (``self_collision``: a
    negative-weight contact count), which the reward manager still holds when the curriculum
    runs (``ManagerBasedRlEnv._reset_idx`` computes the curricula before it resets the rewards).
    The judge fails any self-contact, so a window can charge a collision to the cap whether or
    not the episode was terminated by it."""
    sums = getattr(env.reward_manager, "_episode_sums", None)
    if sums is None or term_name not in sums:
        raise ValueError(f"fail_on_self_collision needs the reward term '{term_name}'")
    return sums[term_name][env_ids] != 0.0


def terrain_levels_tracking(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    promote_ratio: float = 0.8,
    demote_ratio: float = 0.4,
    min_expected_m: float = 4.0,
    promote_ratio_by_terrain: dict[str, float] | None = None,
    fall_at_location: bool = False,
    exclude_stack: bool = False,
) -> dict[str, torch.Tensor]:
    """Promote/demote terrain level on how much of the COMMANDED run was done.

    ``exclude_stack``: an episode run under :func:`stack_levels`' stacked disturbances neither promotes nor
    demotes (its outcome moves the stack level instead). Off (default) = every episode counts.

    ``fall_at_location``: a fast robot leaves its spawn tile within seconds (24 m
    tile, 5 m/s: ~2.4 s) and runs onto the next row (+-1 level) or another
    sub-terrain. With it on, a fall demotes only if it happened on the env's own
    column at or below its own level; a fall on another sub-terrain, a harder
    row or the border leaves the level alone (it still blocks promotion). Also
    logs ``offtile_frac`` (episodes ending off the spawn tile),
    ``offtile_fall_frac`` (falls off it) and ``fall_at/<name>`` (falls per
    column where they happened / episodes ending there).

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
    loc_out: dict[str, torch.Tensor] = {}
    if fall_at_location and types0 is not None and env_ids.numel() > 0:
        er, ec, on = _end_tile(env, env_ids)
        own_r = terrain.terrain_levels[env_ids].long()
        own_c = types0[env_ids].long()
        fell_charged = fell & on & (ec == own_c) & (er <= own_r)
        move_down = fell_charged | (tested & (ratio < demote_ratio))
        offtile = ~(on & (er == own_r) & (ec == own_c))
        loc_out["offtile_frac"] = offtile.float().mean()
        loc_out["offtile_fall_frac"] = (fell & offtile).float().sum() / fell.float().sum().clamp(min=1.0)
        for i, name in enumerate(gen0.sub_terrains.keys()):
            m = on & (ec == i)
            if bool(m.any()):
                loc_out[f"fall_at/{name}"] = fell[m].float().mean()
    else:
        move_down = fell | (tested & (ratio < demote_ratio))

    # First reset happens before any step: positions are spawn poses, not runs.
    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)
    if exclude_stack:
        sc = stack_scale(env)
        if sc is not None:
            plain = sc[env_ids] <= 0.0
            move_up = move_up & plain
            move_down = move_down & plain

    terrain.update_env_origins(env_ids, move_up, move_down)

    levels = terrain.terrain_levels.float()
    n = max(int(env_ids.numel()), 1)
    out = {
        "mean": levels.mean(),
        "max": levels.max(),
        "promoted_frac": move_up.float().sum() / n,
        "demoted_frac": move_down.float().sum() / n,
        **loc_out,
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
    max_abs_err_up_frac: float | None = None,
    max_abs_err_down_frac: float | None = None,
    max_drop_below_best: float | None = None,
    exam_env_frac: float | None = None,
    min_accel_frac: float | None = None,
    accel_ref_windows: int = 3,
    accel_min_count: int = 50,
    fall_at_location: bool = False,
    reset_best_on_resume: bool = False,
    fail_on_self_collision: bool = False,
    self_collision_term: str = "self_collision",
    raise_ceiling: float | None = None,
) -> dict[str, torch.Tensor]:
    """Fleet-wide forward speed cap gated on tracking AT the cap.

    ``fail_on_self_collision``: an exam episode with any self-contact (episode sum of the reward
    term ``self_collision_term`` is non-zero) counts as a fall, so the cap only rises while the
    exam runs collision-free, as the judge requires.

    ``raise_ceiling`` (None = off): the cap may not be RAISED above this value; a cap already above
    it (a resumed checkpoint's) is kept, not lowered. Freezes the fleet cap at a value while the
    terrain curriculum catches up (the report's "do not raise the fleet cap while at-cap tracking
    and terrain mastery fail").

    ``reset_best_on_resume``: when a resume restores the speed state, start the
    best cap at the restored cap instead of the checkpoint's best. Otherwise
    ``max_drop_below_best`` measures from a best the checkpoint reached in its
    own task: model_36899 carries cap 5.8 with best 6.2, so on a 0.2 m/s
    drop limit the floor was 6.0 and the first exam's "lower" lifted the cap to
    6.0, where it stayed with 1.0 m/s of at-cap error against a 0.84 m/s bar.
    A restore is detected as the best cap differing from the value this
    function last wrote (``_xt_best_cap_written``, never checkpointed).

    ``fall_at_location``: count an exam fall only if it happened on an
    ``exam_terrains`` column (the env's own column when None), not after the
    robot ran onto another sub-terrain or the border.

    The twist term accumulates, per episode, the forward error of steps whose
    command sits near the cap (``band_x_*``: |cmd_x| > max(0.75*cap, 0.5),
    probe envs excluded), using the simulator's TRUE velocity. Finished
    episodes are pooled into a window; once the window holds ``min_count``
    band steps it is judged on

        rel_err   = sum|cmd_x - v_x| / sum|cmd_x|     (relative, so the bar does
                                                       not tighten as cap grows)
        fall_frac = falls / episodes that spent time in the band
                    (falls during a sprint-lane segment excluded, logged
                    separately as atcap_sprint_fall_frac)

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

    ``max_abs_err_up_frac`` / ``max_abs_err_down_frac`` (None = off) scale those
    two absolute bars with the cap: the bar is ``max(bar, frac * cap)``. A fixed
    0.35 m/s is 10.6% of a 3.3 m/s cap but 5.8% of 6 m/s, a far stricter test
    than the relative ``promote_err``; scaled, the bars stay ~10% / ~15% of the
    cap above 3.5 m/s and are unchanged below it.

    ``max_drop_below_best`` (m/s, None = off): never demote more than this below
    the highest cap reached (``_xt_speed_best_cap_x``; on a resume from a
    checkpoint saved before that key, the restored cap). A demotion lowers the
    tracking weights, the sprint-lane ceiling and the at-cap commands with it,
    so one bad exam can start a slide: in SprintTrotWide the cap fell 4.7 -> 3.7
    in 430 iterations, below the 3.87 m/s wheel rolling limit.

    ``exam_env_frac`` (None = off): a fixed group of this fraction of ALL envs,
    taken evenly from those on ``exam_terrains``, is kept in
    ``_xt_speed_exam_env``; only they are examined, and the MoE runner makes
    them act with the policy mean. Judged on stochastic rollouts the at-cap
    error held 0.49-0.68 m/s while the mean policy (model_19000, sim2sim)
    tracked 5.0 m/s within 0.06: the exam measured the exploration noise.

    ``min_accel_frac`` (None = off) also blocks a raise while the exam envs'
    mean acceleration after a command step (the twist term's ``rise_*``
    metrics: sum of starting gaps / sum of times to reach the command) is
    below this fraction of a reference, the mean of the first
    ``accel_ref_windows`` windows with at least ``accel_min_count`` timed
    steps (``_xt_speed_accel_ref``, kept across resumes). With
    ``band_settle_s`` the error bars score only settled tracking; this keeps
    the cap from rising on a policy that got there by reacting more slowly.
    The reference is a floor against regression, not a target: the
    reachable acceleration falls as the cap nears the actuator limits.

    State lives on ``env._xt_speed_*`` so the runner checkpoints it. The exam
    env mask is one of those; a mask restored from a run with another terrain
    layout (or never matching ``exam_terrains``) is rebuilt on first use.
    """
    term = env.command_manager.get_term(command_name)
    assert term is not None
    # Checked once per mask OBJECT: the env's first reset (inside its
    # constructor) builds one, then a resume replaces it with the checkpoint's,
    # which is checked again. ``_xt_exam_mask_seen`` is not ``_xt_speed_*``,
    # so it is never saved.
    if exam_env_frac is not None and (
        getattr(env, "_xt_speed_exam_env", None) is None
        or getattr(env, "_xt_exam_mask_seen", None) is not env._xt_speed_exam_env
    ):
        mask = getattr(env, "_xt_speed_exam_env", None)
        if mask is None or not _exam_mask_valid(env, mask, exam_terrains):
            if mask is not None:
                print("[INFO] speed exam: restored exam-env mask has envs off the exam terrain "
                      "(terrain layout changed); rebuilt")
            env._xt_speed_exam_env = _exam_env_mask(env, exam_env_frac, exam_terrains)
        env._xt_exam_mask_seen = env._xt_speed_exam_env
    if exam_env_frac is not None and env_ids.numel() > 0:
        env_ids = env_ids[env._xt_speed_exam_env[env_ids]]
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
        fell = env.termination_manager.terminated[env_ids]
        if fail_on_self_collision:
            fell = fell | _self_collided(env, env_ids, self_collision_term)
        fell = fell & in_band
        # A fall during a SPRINT segment (twist's sprint lane: a 3.5-6 m/s
        # command above the cap that never certifies) is not a fall at the cap:
        # the episode only had at-cap steps in an earlier segment. Charging it
        # to the exam held the cap down for exploring leg propulsion, so it is
        # left out of the gate and only logged (``atcap_sprint_fall_frac``).
        # This runs before the command reset, so the flag is the falling segment's.
        sprint = getattr(term, "is_sprint_env", None)
        sprint_fell = fell & sprint[env_ids] if sprint is not None else torch.zeros_like(fell)
        fell = fell & ~sprint_fell
        if fall_at_location:
            # Only falls on the exam's own ground count: an exam robot that ran
            # off the flat column onto rough ground and fell failed no flat exam.
            fell = _fell_on_columns(env, env_ids, fell, _column_ids(env, exam_terrains))
        zero = cnt.sum() * 0.0
        rise = [term.metrics[k][env_ids].sum() if k in term.metrics else zero
                for k in ("rise_gap", "rise_time", "rise_seg", "rise_cnt")]
        # One host sync per curriculum call, not per term.
        sums = torch.stack((
            term.metrics["band_x_err"][env_ids].sum(),
            term.metrics["band_x_mag"][env_ids].sum(),
            cnt.sum(),
            in_band.float().sum(),
            fell.float().sum(),
            sprint_fell.float().sum(),
            *rise,
        )).tolist()
        env._xt_speed_win_err += sums[0]
        env._xt_speed_win_mag += sums[1]
        env._xt_speed_win_cnt += sums[2]
        env._xt_speed_win_eps += sums[3]
        env._xt_speed_win_falls += sums[4]
        # getattr: speed state restored from a checkpoint saved before this key.
        env._xt_speed_win_sprint_falls = getattr(env, "_xt_speed_win_sprint_falls", 0.0) + sums[5]
        for k, v in zip(("gap", "time", "seg", "cnt"), sums[6:10]):
            name = f"_xt_speed_win_rise_{k}"
            setattr(env, name, getattr(env, name, 0.0) + v)

    if reset_best_on_resume:
        written = getattr(env, "_xt_best_cap_written", None)
        best = getattr(env, "_xt_speed_best_cap_x", None)
        if written is not None and best is not None and best != written:
            print(f"[INFO] speed exam: restored best cap {best:.2f} reset to the restored cap "
                  f"{env._xt_speed_cap_x:.2f} (reset_best_on_resume)")
            env._xt_speed_best_cap_x = env._xt_speed_cap_x
    # Before the exam: a cap restored from a checkpoint saved without this key
    # counts as reached.
    env._xt_speed_best_cap_x = max(getattr(env, "_xt_speed_best_cap_x", env._xt_speed_cap_x), env._xt_speed_cap_x)
    if env._xt_speed_win_cnt >= min_count and env._xt_speed_win_eps >= min_episodes:
        rel_err = env._xt_speed_win_err / max(env._xt_speed_win_mag, 1e-6)
        abs_err = env._xt_speed_win_err / max(env._xt_speed_win_cnt, 1.0)
        fall_frac = env._xt_speed_win_falls / max(env._xt_speed_win_eps, 1.0)
        env._xt_speed_rel_err = rel_err
        env._xt_speed_abs_err = abs_err
        env._xt_speed_fall_frac = fall_frac
        env._xt_speed_sprint_fall_frac = (
            getattr(env, "_xt_speed_win_sprint_falls", 0.0) / max(env._xt_speed_win_eps, 1.0)
        )
        env._xt_speed_win_err = env._xt_speed_win_mag = env._xt_speed_win_cnt = 0.0
        env._xt_speed_win_eps = env._xt_speed_win_falls = 0.0
        env._xt_speed_win_sprint_falls = 0.0
        accel_ok = _judge_accel(env, min_accel_frac, accel_ref_windows, accel_min_count)
        if env.common_step_counter - env._xt_speed_last_change >= cooldown_steps:
            cap = env._xt_speed_cap_x
            err_ok = rel_err < promote_err or abs_err < promote_abs_err
            err_bad = rel_err > demote_err and abs_err > 2.0 * promote_abs_err
            # Optional absolute ceiling on raising: at high caps a small RELATIVE
            # error is still a large shortfall (15% at 4 m/s = 0.6 m/s).
            up_bar, down_bar = max_abs_err_up, max_abs_err_down
            if up_bar is not None and max_abs_err_up_frac is not None:
                up_bar = max(up_bar, max_abs_err_up_frac * cap)
            if down_bar is not None and max_abs_err_down_frac is not None:
                down_bar = max(down_bar, max_abs_err_down_frac * cap)
            if up_bar is not None and abs_err >= up_bar:
                err_ok = False
            if down_bar is not None and abs_err > down_bar:
                err_bad = True
            if err_ok and accel_ok and fall_frac < max_fall_frac_up:
                cap += step
            elif err_bad or fall_frac > min_fall_frac_down:
                cap -= step
            floor = x_min
            if max_drop_below_best is not None:
                floor = max(floor, env._xt_speed_best_cap_x - max_drop_below_best)
            cap = min(max(cap, floor), x_max)
            if raise_ceiling is not None and cap > env._xt_speed_cap_x:
                cap = min(cap, max(float(raise_ceiling), env._xt_speed_cap_x))
            if cap != env._xt_speed_cap_x:
                env._xt_speed_cap_x = cap
                env._xt_speed_last_change = env.common_step_counter

    cap = env._xt_speed_cap_x
    env._xt_speed_best_cap_x = max(getattr(env, "_xt_speed_best_cap_x", cap), cap)
    env._xt_best_cap_written = env._xt_speed_best_cap_x
    term.cfg.ranges.lin_vel_x = (-min(x_reverse, cap), cap)

    return {
        "speed_cap_x": torch.tensor(cap),
        "atcap_rel_err": torch.tensor(env._xt_speed_rel_err),
        "atcap_abs_err": torch.tensor(getattr(env, "_xt_speed_abs_err", float("nan"))),
        "atcap_fall_frac": torch.tensor(env._xt_speed_fall_frac),
        "atcap_sprint_fall_frac": torch.tensor(getattr(env, "_xt_speed_sprint_fall_frac", float("nan"))),
        "atcap_accel": torch.tensor(getattr(env, "_xt_speed_accel", float("nan"))),
        "atcap_accel_ref": torch.tensor(getattr(env, "_xt_speed_accel_ref", float("nan"))),
        "atcap_rise_reach_frac": torch.tensor(getattr(env, "_xt_speed_rise_reach_frac", float("nan"))),
    }


def _judge_accel(env, min_frac: float | None, ref_windows: int, min_count: int) -> bool:
    """Close the window's rise sums: log the mean acceleration and reach
    fraction, build the reference, and say whether a raise is allowed."""
    g = getattr(env, "_xt_speed_win_rise_gap", 0.0)
    t = getattr(env, "_xt_speed_win_rise_time", 0.0)
    seg = getattr(env, "_xt_speed_win_rise_seg", 0.0)
    cnt = getattr(env, "_xt_speed_win_rise_cnt", 0.0)
    for k in ("gap", "time", "seg", "cnt"):
        setattr(env, f"_xt_speed_win_rise_{k}", 0.0)
    if cnt < min_count or t <= 0.0:
        return True  # too few timed steps to judge: do not block
    accel = g / t
    env._xt_speed_accel = accel
    env._xt_speed_rise_reach_frac = cnt / max(seg, 1.0)
    if not hasattr(env, "_xt_speed_accel_ref"):
        env._xt_speed_accel_ref_sum = getattr(env, "_xt_speed_accel_ref_sum", 0.0) + accel
        env._xt_speed_accel_ref_n = getattr(env, "_xt_speed_accel_ref_n", 0) + 1
        if env._xt_speed_accel_ref_n >= ref_windows:
            env._xt_speed_accel_ref = env._xt_speed_accel_ref_sum / env._xt_speed_accel_ref_n
        return True  # no reference yet
    if min_frac is None:
        return True
    return accel >= min_frac * env._xt_speed_accel_ref


def _exam_mask_valid(env: "ManagerBasedRlEnv", mask: torch.Tensor, exam_terrains: tuple[str, ...] | None) -> bool:
    """One entry per env and every selected env on ``exam_terrains`` (any
    env when there is no curriculum terrain or no restriction)."""
    if mask.shape != (env.num_envs,):
        return False
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    gen = terrain.cfg.terrain_generator if terrain is not None else None
    if not exam_terrains or gen is None or getattr(terrain, "terrain_types", None) is None:
        return True
    names = list(gen.sub_terrains.keys())
    ok = torch.zeros(env.num_envs, dtype=torch.bool, device=terrain.terrain_types.device)
    for k in [names.index(t) for t in exam_terrains if t in names]:
        ok |= terrain.terrain_types == k
    return not bool((mask.to(ok.device) & ~ok).any())


def _exam_env_mask(env: "ManagerBasedRlEnv", frac: float, exam_terrains: tuple[str, ...] | None) -> torch.Tensor:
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


def episode_continuation(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "continuation",
) -> dict[str, float]:
    """Capture hook for :class:`.commands.EpisodeContinuationCommand`.

    Not a curriculum: it rides on the curriculum manager because that is the
    only manager mjlab runs at reset BEFORE ``sim.reset`` wipes the terminal
    state. It moves no difficulty level and no speed range (the speed cap stays
    with ``speed_from_tracking``). Logs ``eligible_frac`` / ``continue_frac``
    of the resetting envs.
    """
    return env.command_manager.get_term(command_name).capture(env_ids)


def tracking_weight_from_speed_cap(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    terms: tuple[str, ...],
    cap_ref: float,
    cap_full: float,
    gain: float,
) -> dict[str, torch.Tensor]:
    """Raise the tracking rewards' weights as the speed cap rises (HOUND).

    HOUND (Shin et al., arXiv 2312.17507, Sec. III-E.3): the penalties that grow
    with speed (joint torque, joint speed, ...) make a fast robot give up
    tracking, so the tracking weights are raised gradually with the command
    range. Here weight = base * (1 + gain * clip((cap - cap_ref) /
    (cap_full - cap_ref), 0, 1)), with the cap from ``speed_from_tracking``
    (this term must come after it). The scale is a function of the cap alone,
    so a resume, which restores the cap, restores it too.
    """
    rm = env.reward_manager
    if not hasattr(env, "_xt_trackw_base"):
        env._xt_trackw_base = {t: float(rm.get_term_cfg(t).weight) for t in terms}
    cap = float(getattr(env, "_xt_speed_cap_x", cap_ref))
    frac = min(max((cap - cap_ref) / (cap_full - cap_ref), 0.0), 1.0)
    scale = 1.0 + gain * frac
    for t, w in env._xt_trackw_base.items():
        rm.get_term_cfg(t).weight = w * scale
    return {"weight_scale": torch.tensor(scale)}


def cost_weight_curriculum(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    k0: float = 0.3,
    kd: float = 0.997,
    steps_per_update: int = 24,
    exclude: tuple[str, ...] = ("fall_penalty",),
) -> dict[str, torch.Tensor]:
    """Scale every cost (negative-weight reward term) by a factor that grows
    from ``k0`` to 1 over training (Hwangbo et al., Science Robotics 2019,
    "Learning agile and dynamic motor skills for legged robots", Sec. 4: the
    curriculum factor ``k_c``, ``k_{j+1} = k_j ** k_d`` per update, 0.3 and
    0.997 there).

    Why: from scratch, the full costs of a policy that already runs make
    standing still the best return (the RefScratch run: tracking error equal to
    the command for 470 iterations); scaled down, moving pays before the costs
    shape how. ``k = k0 ** (kd ** j)`` with ``j`` = env steps / ``steps_per_update``
    (the runner's ``num_steps_per_env``): 0.94 at update 1000, 0.997 at 2000. A
    function of the env step counter alone, which a resume restores. The terms
    in ``exclude`` (the fall penalty) keep their full weight; the weights are
    read once, on the first call, so other curricula must not touch these terms.
    """
    rm = env.reward_manager
    if not hasattr(env, "_xt_costw_base"):
        env._xt_costw_base = {
            n: float(rm.get_term_cfg(n).weight)
            for n in rm.active_terms
            if rm.get_term_cfg(n).weight < 0.0 and n not in exclude
        }
    k = float(k0) ** (float(kd) ** (env.common_step_counter / float(steps_per_update)))
    for n, w in env._xt_costw_base.items():
        rm.get_term_cfg(n).weight = w * k
    return {"cost_scale": torch.tensor(k)}


def _fresh_tcap_state(start: float) -> dict[str, float]:
    return {"cap": float(start), "last": 0.0, "err": 0.0, "mag": 0.0, "cnt": 0.0,
            "eps": 0.0, "falls": 0.0, "rel_err": float("nan"), "fall_frac": float("nan"),
            "fall_lo": float("nan"), "fall_hi": float("nan")}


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


def terrain_speed_caps_from_tracking(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    caps: dict[str, tuple[float, float]],
    floor: float = 2.0,
    step: float = 0.25,
    promote_err: float = 0.2,
    demote_err: float = 0.35,
    max_fall_frac_up: float = 0.1,
    min_fall_frac_down: float = 0.25,
    min_count: int = 20000,
    min_episodes: int = 100,
    cooldown_steps: int = 480,
    fall_conf_z: float = 0.0,
    fall_at_location: bool = False,
    clamp_to_start: bool = False,
    promote_abs_err: float | None = None,
    fail_on_self_collision: bool = False,
    self_collision_term: str = "self_collision",
    exclude_stack: bool = False,
    floors: dict[str, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Per-terrain ``||cmd_xy||`` cap, raised while the robot tracks it.

    ``floors``: ``{sub-terrain name: m/s}`` per-column lower bounds on top of ``floor`` (the larger wins). A
    column restored below its floor is raised to it at once. None (default) = ``floor`` only. Used to stop a
    fine-tuning stage from trading a column's speed away (DISTIL_PROGRESS.md §7: in the A10 distillation run the
    uneven cap fell 4.5 -> 1.0 while the terrain rows rose).

    ``exclude_stack``: episodes run under :func:`stack_levels`' stacked disturbances are left out of the
    column windows (their tracking and falls judge the stack level, not the column's cap). Off (default) =
    every episode counts.

    ``fail_on_self_collision``: an episode with any self-contact (episode sum of the reward term
    ``self_collision_term`` is non-zero) counts as a fall in the column's window, so a cap rises
    only on collision-free route completion (the judge fails any self-contact) and falls on
    collisions as it does on falls. Off (default) = terminations only.

    ``promote_abs_err``: also raise on a window whose mean ``||cmd_xy - v_xy||``
    [m/s] is below this, even if ``rel_err`` is above ``promote_err`` (as the
    fleet exam's ``max_abs_err_up``). A relative bar alone is unfair at low
    speed: with ~0.14 m/s of tracking noise a column at a 1.0 m/s cap shows
    ``rel_err`` 0.14 and is stuck between ``promote_err`` 0.12 and
    ``demote_err`` 0.20 for good (Tile40PrivLat1LowCaps, blocks / drop /
    uneven from iteration ~2800). None (default) = off.

    ``fall_at_location``: count a fall for a column only if it happened on that
    column (any row), as in :func:`terrain_levels_tracking`.

    ``clamp_to_start``: a resumed checkpoint brings its own caps, so a new
    ``start`` in ``caps`` would be ignored. With this on, a column whose saved
    state was made under a different start (or none) is pulled down to the new
    start once, and its half-filled window is dropped; a column already at that
    start is left alone, so later resumes keep the learned caps.

    ``caps``: ``{sub-terrain name: (start, ceiling)}`` [m/s]. Each named column
    runs its own exam on the twist term's terrain-cap band (``tcap_*``
    metrics, ``terrain_cap_metrics=True``: steps commanded near that column's
    cap, settled and unpushed, probe and sprint envs excluded). Finished
    episodes on the column are pooled into a window; once it holds
    ``min_count`` band steps and ``min_episodes`` episodes that reached the
    band it is judged on

        rel_err   = sum ||cmd_xy - v_xy|| / sum ||cmd_xy||
        fall_frac = falls / episodes that reached the band (sprint-segment
                    falls excluded, as in :func:`speed_from_tracking`)

    The cap goes up by ``step`` if ``rel_err < promote_err`` and ``fall_hi <
    max_fall_frac_up``, down if ``rel_err > demote_err`` or ``fall_lo >
    min_fall_frac_down``, at most once per ``cooldown_steps`` env steps per
    column, kept in ``[floor, ceiling]``. ``fall_lo`` / ``fall_hi`` are the
    one-sided Wilson bounds on ``fall_frac`` at ``fall_conf_z``
    (:func:`wilson_bounds`); the default 0 judges the point estimate.

    ``fall_conf_z``: one window holds ~100 episodes, so a column whose true
    fall rate is 0.14 still shows < 0.10 in about 1 window in 11 (binomial
    probability 0.09), while > 0.25 has probability 0.001, so with the bars at
    0.10 / 0.25 a cap could only rise.
    SprintTrotSpecBlend climbed every hard column from 3.0 to its 5.0 m/s
    ceiling in ~780 iterations while the logged per-window fall rate averaged
    0.13-0.14 on slopes, blocks and drop. With ``fall_conf_z > 0`` a raise
    needs the window to show, at that confidence, a fall rate below
    ``max_fall_frac_up``, and a cut needs it to show one above
    ``min_fall_frac_down``. The fleet exam
    (:func:`speed_from_tracking`) runs on flat ground only, so without this the
    hard columns keep whatever fixed cap the config gave them: commands they
    cannot follow, or a ceiling that never rises once they can.

    Writes ``twist.cfg.terrain_speed_caps`` (other entries untouched) and drops
    the term's cached cap table. State is ``env._xt_speed_tcap`` (a dict per
    column), which the runner checkpoints with the speed state; a resume from
    a checkpoint without it starts every column at ``start``.
    """
    term = env.command_manager.get_term(command_name)
    assert term is not None
    if "tcap_cnt" not in term.metrics:
        raise ValueError(
            "terrain_speed_caps_from_tracking needs terrain_cap_metrics=True on the "
            f"'{command_name}' command"
        )
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator if terrain is not None else None
    if gen is None or not gen.curriculum or getattr(terrain, "terrain_types", None) is None:
        return {}
    names = list(gen.sub_terrains.keys())
    unknown = sorted(set(caps) - set(names))
    if unknown:
        raise ValueError(f"terrain caps names {unknown} not in sub_terrains {names}")

    state = {k: v for k, v in (getattr(env, "_xt_speed_tcap", None) or {}).items() if k in caps}
    for name, (start, _ceil) in caps.items():
        if name not in state:
            state[name] = _fresh_tcap_state(start)
        elif clamp_to_start and state[name].get("start_applied") != float(start):
            # Resumed state from a different start: pull the cap down to the new
            # start once, drop the half-filled window, then let the exam move it.
            st = state[name]
            st["cap"] = min(st["cap"], float(start))
            st["last"] = 0.0
            for k in ("err", "mag", "cnt", "eps", "falls"):
                st[k] = 0.0
        state[name]["start_applied"] = float(start)
        if floors and name in floors:
            state[name]["cap"] = max(state[name]["cap"], float(floors[name]))
    env._xt_speed_tcap = state

    if env.common_step_counter > 0 and env_ids.numel() > 0:
        types = terrain.terrain_types[env_ids].long()
        cnt = term.metrics["tcap_cnt"][env_ids]
        in_band = cnt > 0
        if exclude_stack:
            sc = stack_scale(env)
            if sc is not None:
                in_band = in_band & (sc[env_ids] <= 0.0)
                cnt = cnt * in_band.float()
        fell = env.termination_manager.terminated[env_ids]
        if fail_on_self_collision:
            fell = fell | _self_collided(env, env_ids, self_collision_term)
        fell = fell & in_band
        sprint = getattr(term, "is_sprint_env", None)
        if sprint is not None:
            fell = fell & ~sprint[env_ids]
        if fall_at_location:
            # Only falls on the column being judged count (any row), not ones
            # after the robot ran onto another sub-terrain or the border.
            fell = _fell_on_columns(env, env_ids, fell, None)
        vals = torch.stack((
            term.metrics["tcap_err"][env_ids] * in_band.float(), term.metrics["tcap_mag"][env_ids] * in_band.float(),
            cnt, in_band.float(), fell.float(),
        ), dim=1)
        sums = torch.zeros(len(names), 5, device=vals.device, dtype=vals.dtype)
        sums = sums.index_add_(0, types, vals).tolist()  # one host sync
        for name in caps:
            s, st = sums[names.index(name)], state[name]
            for k, v in zip(("err", "mag", "cnt", "eps", "falls"), s):
                st[k] += v

    out: dict[str, torch.Tensor] = {}
    for name, (_start, ceil) in caps.items():
        st = state[name]
        if st["cnt"] >= min_count and st["eps"] >= min_episodes:
            rel = st["err"] / max(st["mag"], 1e-6)
            abs_err = st["err"] / max(st["cnt"], 1.0)
            ff = st["falls"] / max(st["eps"], 1.0)
            ff_lo, ff_hi = wilson_bounds(st["falls"], st["eps"], fall_conf_z)
            st["rel_err"], st["fall_frac"], st["fall_lo"], st["fall_hi"] = rel, ff, ff_lo, ff_hi
            for k in ("err", "mag", "cnt", "eps", "falls"):
                st[k] = 0.0
            if env.common_step_counter - st["last"] >= cooldown_steps:
                cap = st["cap"]
                err_ok = rel < promote_err or (promote_abs_err is not None and abs_err < promote_abs_err)
                if err_ok and ff_hi < max_fall_frac_up:
                    cap += step
                elif rel > demote_err or ff_lo > min_fall_frac_down:
                    cap -= step
                lo = max(float(floor), float((floors or {}).get(name, floor)))
                cap = min(max(cap, lo), float(ceil))
                if cap != st["cap"]:
                    st["cap"] = cap
                    st["last"] = float(env.common_step_counter)
        out[f"cap/{name}"] = torch.tensor(st["cap"])
        out[f"rel_err/{name}"] = torch.tensor(st["rel_err"])
        out[f"fall_frac/{name}"] = torch.tensor(st["fall_frac"])
        # get: state restored from a checkpoint saved before these keys
        out[f"fall_lo/{name}"] = torch.tensor(st.get("fall_lo", float("nan")))
        out[f"fall_hi/{name}"] = torch.tensor(st.get("fall_hi", float("nan")))

    current = dict(term.cfg.terrain_speed_caps)
    merged = {**current, **{name: state[name]["cap"] for name in caps}}
    if merged != current:
        term.cfg.terrain_speed_caps = merged
        term._cap_table = None
    return out


def terrain_band_speed_caps_from_tracking(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    caps: dict[str, tuple[float, float]],
    row_edges: tuple[int, ...],
    floor: float = 2.0,
    step: float = 0.25,
    promote_err: float = 0.2,
    demote_err: float = 0.35,
    max_fall_frac_up: float = 0.1,
    min_fall_frac_down: float = 0.25,
    min_count: int = 20000,
    min_episodes: int = 100,
    cooldown_steps: int = 480,
    fall_conf_z: float = 0.0,
    fall_at_location: bool = False,
) -> dict[str, torch.Tensor]:
    """:func:`terrain_speed_caps_from_tracking` per row band: each named column
    keeps one ``||cmd_xy||`` cap per band of terrain rows (``row_edges``, the
    rows where a new band starts; must equal the twist cfg's
    ``terrain_cap_row_edges``), each judged on its own window of the episodes
    that ran in that band, with the same thresholds.

    Why: with one cap per column, the episodes on every row of the column are
    pooled. In the RsiImit run, as the fleet climbed (mean terrain row 6.4 ->
    11.8, iterations 40500 -> 44000) the column caps fell (random_rough 5.5 ->
    4.6, obstacles 5.0 -> 4.5, uneven 5.25 -> 5.0 m/s): the hard rows' errors
    and falls pulled the easy rows' cap down, while the hard rows were still
    commanded the pooled cap.

    A band's cap is never above the band below it (harder rows never faster),
    so a sparsely visited hard band cannot keep a cap its easier neighbour lost.
    The band an episode is credited to is the row it ran on
    (``twist.episode_terrain_level``), not the row the terrain curriculum has
    just moved it to.

    Writes ``twist.cfg.terrain_band_speed_caps`` and drops the term's cached
    band table. State is ``env._xt_speed_tcap_band`` (``{column: [band
    state, ...]}``), checkpointed by the runner with the other ``_xt_speed``
    state. Resuming a checkpoint that has only per-column state
    (``env._xt_speed_tcap``, from :func:`terrain_speed_caps_from_tracking`)
    seeds every band of a column at that column's cap, once, and drops the
    per-column state.
    """
    term = env.command_manager.get_term(command_name)
    assert term is not None
    if "tcap_cnt" not in term.metrics:
        raise ValueError(
            "terrain_band_speed_caps_from_tracking needs terrain_cap_metrics=True on the "
            f"'{command_name}' command"
        )
    if tuple(row_edges) != tuple(term.cfg.terrain_cap_row_edges):
        raise ValueError(f"row_edges {row_edges} != the command's terrain_cap_row_edges "
                         f"{term.cfg.terrain_cap_row_edges}")
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator if terrain is not None else None
    if gen is None or not gen.curriculum or getattr(terrain, "terrain_types", None) is None:
        return {}
    names = list(gen.sub_terrains.keys())
    unknown = sorted(set(caps) - set(names))
    if unknown:
        raise ValueError(f"terrain caps names {unknown} not in sub_terrains {names}")
    n_bands = len(row_edges) + 1
    edges = [0, *row_edges, None]

    state = {k: v for k, v in (getattr(env, "_xt_speed_tcap_band", None) or {}).items() if k in caps}
    for name, (start, _ceil) in caps.items():
        if name not in state or len(state[name]) != n_bands:
            state[name] = [_fresh_tcap_state(start) for _ in range(n_bands)]
    column = getattr(env, "_xt_speed_tcap", None)
    if column:  # a per-column checkpoint was just restored: seed the bands from it
        for name, (_start, ceil) in caps.items():
            if name in column:
                cap = min(max(float(column[name]["cap"]), float(floor)), float(ceil))
                state[name] = [_fresh_tcap_state(cap) for _ in range(n_bands)]
        del env._xt_speed_tcap
    env._xt_speed_tcap_band = state

    if env.common_step_counter > 0 and env_ids.numel() > 0:
        types = terrain.terrain_types[env_ids].long()
        bands = term.terrain_band(term.episode_terrain_level[env_ids])
        cell = types * n_bands + bands
        cnt = term.metrics["tcap_cnt"][env_ids]
        in_band = cnt > 0
        fell = env.termination_manager.terminated[env_ids] & in_band
        sprint = getattr(term, "is_sprint_env", None)
        if sprint is not None:
            fell = fell & ~sprint[env_ids]
        if fall_at_location:
            # Only falls on the column being judged count (any row), not ones
            # after the robot ran onto another sub-terrain or the border.
            fell = _fell_on_columns(env, env_ids, fell, None)
        vals = torch.stack((
            term.metrics["tcap_err"][env_ids], term.metrics["tcap_mag"][env_ids],
            cnt, in_band.float(), fell.float(),
        ), dim=1)
        sums = torch.zeros(len(names) * n_bands, 5, device=vals.device, dtype=vals.dtype)
        sums = sums.index_add_(0, cell, vals).tolist()  # one host sync
        for name in caps:
            c = names.index(name)
            for b in range(n_bands):
                st = state[name][b]
                for k, v in zip(("err", "mag", "cnt", "eps", "falls"), sums[c * n_bands + b]):
                    st[k] += v

    out: dict[str, torch.Tensor] = {}
    for name, (_start, ceil) in caps.items():
        prev_cap = float("inf")
        for b in range(n_bands):
            st = state[name][b]
            if st["cnt"] >= min_count and st["eps"] >= min_episodes:
                rel = st["err"] / max(st["mag"], 1e-6)
                ff = st["falls"] / max(st["eps"], 1.0)
                ff_lo, ff_hi = wilson_bounds(st["falls"], st["eps"], fall_conf_z)
                st["rel_err"], st["fall_frac"], st["fall_lo"], st["fall_hi"] = rel, ff, ff_lo, ff_hi
                for k in ("err", "mag", "cnt", "eps", "falls"):
                    st[k] = 0.0
                if env.common_step_counter - st["last"] >= cooldown_steps:
                    cap = st["cap"]
                    if rel < promote_err and ff_hi < max_fall_frac_up:
                        cap += step
                    elif rel > demote_err or ff_lo > min_fall_frac_down:
                        cap -= step
                    cap = min(max(cap, float(floor)), float(ceil))
                    if cap != st["cap"]:
                        st["cap"] = cap
                        st["last"] = float(env.common_step_counter)
            st["cap"] = min(st["cap"], prev_cap)  # never faster than the easier band
            prev_cap = st["cap"]
            lo, hi = edges[b], edges[b + 1]
            tag = f"{name}/r{lo}-{hi - 1}" if hi is not None else f"{name}/r{lo}+"
            out[f"cap/{tag}"] = torch.tensor(st["cap"])
            out[f"rel_err/{tag}"] = torch.tensor(st["rel_err"])
            out[f"fall_frac/{tag}"] = torch.tensor(st["fall_frac"])

    current = dict(term.cfg.terrain_band_speed_caps)
    merged = {**current, **{name: tuple(st["cap"] for st in state[name]) for name in caps}}
    if merged != current:
        term.cfg.terrain_band_speed_caps = merged
        term._band_table = None
    return out


def latency_levels(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    start_max_lag: int,
    final_max_lag: int,
    steps_per_level: int,
) -> dict[str, torch.Tensor]:
    """Fleet-wide ceiling of the per-episode actuator latency, in physics steps:
    ``start_max_lag`` on this run's first call, one step more every
    ``steps_per_level`` env steps after it, up to ``final_max_lag``. Stored as
    ``env._xt_latency_max_lag``; the reset event :func:`.domain_randomization.actuator_latency`
    draws each episode's lag below it. Counted from the first call of this
    process (not saved: a resume starts the ramp again).

    Why: model_39300 was trained with the legs' command 1-4 physics steps (5-20 ms)
    late, resampled every step, and the wheels not delayed; the sweep holds
    one latency (10 / 20 / 30 ms) on every actuator for a whole run, and 20 and
    30 ms self-collide (group G) and are part of every group-H stack.

    The first call comes from the env's initial reset, before ``--resume``
    restores ``common_step_counter`` from the checkpoint (iterations x
    ``num_steps_per_env``, ~885k at model_36899), so a jump of more than ``steps_per_level`` between calls is
    taken as that restore and the ramp's origin moves with it. Envs reset every
    few steps in a fleet, and a single episode is far shorter than a level."""
    now = int(env.common_step_counter)
    if not hasattr(env, "_xt_latency_t0"):
        env._xt_latency_t0 = env._xt_latency_last = now
    if now - env._xt_latency_last > int(steps_per_level) or now < env._xt_latency_last:
        env._xt_latency_t0 += now - env._xt_latency_last
    env._xt_latency_last = now
    steps = now - env._xt_latency_t0
    level = min(int(start_max_lag) + steps // max(int(steps_per_level), 1), int(final_max_lag))
    env._xt_latency_max_lag = level
    return {"max_lag": torch.tensor(float(level)), "max_ms": torch.tensor(level * env.physics_dt * 1e3)}


def reward_weight_ramp(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    terms: tuple[str, ...],
    ramp_steps: int,
    max_gap: int = 500,
) -> dict[str, torch.Tensor]:
    """Ramp the weights of the reward ``terms`` linearly from 0 to their configured value over ``ramp_steps``
    env steps of THIS run, then hold them.

    For costs added on a resume that the checkpoint's policy violates at once (the wheel headroom terms on a
    policy whose wheel action sits far past the clip): at full weight on the first update the advantage
    jump moves the policy far in one step (WheelMean without its warm-up: first-update ``kl_all`` 1.08,
    REPORT_stage_analysis.md 12.6). The ramp's origin is the first call; a jump of the env step counter by
    more than ``max_gap`` between two calls (``--resume`` restoring it after the initial reset) moves the
    origin with it, as in :func:`latency_levels`. Not saved: a resume starts the ramp again."""
    del env_ids
    rm = env.reward_manager
    if not hasattr(env, "_xt_wramp_base"):
        env._xt_wramp_base = {t: float(rm.get_term_cfg(t).weight) for t in terms}
    now = int(env.common_step_counter)
    if not hasattr(env, "_xt_wramp_t0"):
        env._xt_wramp_t0 = env._xt_wramp_last = now
    if now - env._xt_wramp_last > int(max_gap) or now < env._xt_wramp_last:
        env._xt_wramp_t0 += now - env._xt_wramp_last
    env._xt_wramp_last = now
    frac = min(max((now - env._xt_wramp_t0) / max(int(ramp_steps), 1), 0.0), 1.0)
    for t, w in env._xt_wramp_base.items():
        rm.get_term_cfg(t).weight = w * frac
    return {"frac": torch.tensor(frac)}


def stack_scale(env: "ManagerBasedRlEnv") -> torch.Tensor | None:
    """``[num_envs]`` stacked-disturbance intensity of each env's CURRENT episode (0 = not a stack episode),
    written by :func:`stack_levels`; None when no stack curriculum runs."""
    s = getattr(env, "_xt_stack_scale", None)
    return s if s is not None and s.shape == (env.num_envs,) else None


def stack_levels(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    terrains: tuple[str, ...],
    command_name: str = "twist",
    env_frac: float = 0.3,
    start: float = 0.3,
    step: float = 0.1,
    min_level: float = 0.1,
    max_level: float = 1.2,
    draw_low: float = 0.6,
    min_episodes: int = 300,
    promote_pass: float = 0.75,
    demote_pass: float = 0.5,
    conf_z: float = 1.645,
    min_progress: float = 0.6,
    min_expected_m: float = 4.0,
    self_collision_term: str = "self_collision",
) -> dict[str, torch.Tensor]:
    """Stacked-disturbance curriculum on the obstacle columns (the judge's group H, Findings rank 2).

    Every single disturbance passes alone in the sweeps and ``stack_flat`` passes, but ``stack_bars`` fails
    for all 20 checkpoints and ``stack_uneven`` for nearly all (REPORT_stage_analysis.md 4.6, 14.8); the
    one-factor-out re-run (12.5) shows no single factor whose removal rescues clear_6800. In training the
    factors are drawn independently (payload, row-scaled push and friction, latency up to 15 ms), so the
    whole stack on an obstacle is rare, and the Robust stage's higher frequency everywhere did not help.

    Here, at every reset, ``env_frac`` of the envs whose column is in ``terrains`` run a STACK episode with
    intensity ``s ~ U(draw_low, 1) x level`` (the reset events with ``stack=True`` read it through
    :func:`stack_scale`): at ``s`` = 1 payload carried for sure with the COM on the eval's corner, pushes at
    full force every 2-4 s, wheel friction 0.3-1.0 and 20-25 ms of actuator latency (the sweep's stack: 10 kg
    at +7/+7/+14 cm, three 250 N pushes, friction 0.3-1.0, 20 ms). The others keep the parent's draws.

    The level moves on the finished stack episodes: a PASS is the judge's (no fall, no self-contact: episode
    sum of ``self_collision_term`` is 0) and, when the episode asked for at least ``min_expected_m``, at least
    ``min_progress`` of the commanded distance covered. Once ``min_episodes`` are pooled, the level goes up
    by ``step`` if the one-sided Wilson lower bound on the pass rate (``conf_z``) is at least
    ``promote_pass``, down if the upper bound is below ``demote_pass``, within ``[min_level, max_level]``.
    ``max_level`` 1.2 lets the top draws exceed the eval stack.

    Put this term LAST in ``cfg.curriculum``: the terrain curricula read this env's flag for the episode that
    is ending (``exclude_stack``) before it is redrawn here. Speed-exam envs are never stack envs. State:
    ``env._xt_stack`` (not saved: a resume starts at ``start``)."""
    from .domain_randomization import speed_exam_env_mask, terrain_column_mask  # noqa: PLC0415

    dev = env.device
    scale = getattr(env, "_xt_stack_scale", None)
    if scale is None or scale.shape != (env.num_envs,):
        scale = env._xt_stack_scale = torch.zeros(env.num_envs, device=dev)
    st = getattr(env, "_xt_stack", None)
    if st is None:
        st = env._xt_stack = {"level": float(start), "n": 0.0, "k": 0.0, "pass": float("nan"),
                              "lo": float("nan"), "hi": float("nan")}
    ids = env_ids.to(dev, dtype=torch.long)

    if env.common_step_counter > 0 and ids.numel() > 0:
        was = scale[ids] > 0.0
        if bool(was.any()):
            term = env.command_manager.get_term(command_name)
            robot = env.scene["robot"]
            fell = env.termination_manager.terminated[ids] | _self_collided(env, ids, self_collision_term)
            actual = robot.data.root_link_pos_w[ids, :2] - env.scene.env_origins[ids, :2]
            expected = torch.stack((term.metrics["expected_net_dx"][ids], term.metrics["expected_net_dy"][ids]), dim=1)
            exp_norm = torch.norm(expected, dim=1)
            ratio = (actual * expected).sum(dim=1) / exp_norm.clamp(min=1e-6).square()
            tested = exp_norm >= float(min_expected_m)
            ok = ~fell & (~tested | (ratio >= float(min_progress)))
            n, k = torch.stack((was.float().sum(), (ok & was).float().sum())).tolist()
            st["n"] += n
            st["k"] += k
    if env.common_step_counter > 0 and st["n"] >= float(min_episodes):
        lo, hi = wilson_bounds(st["k"], st["n"], float(conf_z))
        st["pass"], st["lo"], st["hi"] = st["k"] / st["n"], lo, hi
        if lo >= float(promote_pass):
            st["level"] = min(st["level"] + float(step), float(max_level))
        elif hi < float(demote_pass):
            st["level"] = max(st["level"] - float(step), float(min_level))
        st["n"] = st["k"] = 0.0

    if ids.numel() > 0:
        pick = terrain_column_mask(env, ids, tuple(terrains)) & ~speed_exam_env_mask(env, ids)
        gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
        if gen is None or not gen.curriculum:  # play / eval: no columns, no stack episodes
            pick = torch.zeros_like(pick)
        pick &= torch.rand(ids.numel(), device=dev) < float(env_frac)
        draw = (float(draw_low) + torch.rand(ids.numel(), device=dev) * (1.0 - float(draw_low))) * st["level"]
        scale[ids] = torch.where(pick, draw, torch.zeros_like(draw))

    return {
        "level": torch.tensor(st["level"]),
        "pass_rate": torch.tensor(st["pass"]),
        "pass_lo": torch.tensor(st["lo"]),
        "stack_frac": (scale > 0.0).float().mean(),
    }
