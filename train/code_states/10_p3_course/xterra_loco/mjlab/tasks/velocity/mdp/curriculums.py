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


# ---------------------------------------------------------------- TG teacher (spec 6)
def _iteration(env: "ManagerBasedRlEnv", steps_per_iter: int) -> int:
    """PPO iteration from the env step counter (``common_step_counter`` is checkpointed by mjlab,
    so the value survives a resume; ``steps_per_iter`` = the runner's ``num_steps_per_env``)."""
    return int(env.common_step_counter) // int(steps_per_iter)


def sprint_lane_switch(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    clock_name: str = "gait_clock",
    cap_on: float = 3.0,
    hi0: float = 4.5,
    hi_step: float = 0.25,
    hi_max: float = 6.0,
    max_deficit: float = 0.3,
    window_iters: int = 50,
    rel_on: float = 0.7,
    lo: float = 3.5,
    steps_per_iter: int = 24,
) -> dict[str, torch.Tensor]:
    """Sprint lane of the TG teacher (spec 6): off until the exam cap reaches ``cap_on``.

    While ``env._xt_speed_cap_x < cap_on`` the twist term's ``rel_sprint_envs`` is held at 0. On
    the first call at or above it the lane switches on for good (``rel_sprint_envs = rel_on``) and
    the iteration is stored in ``env._xt_speed_sprint_on_iter`` (0-d tensor, -1 while off). The
    top of the lane, ``env._xt_speed_sprint_hi`` (0-d tensor, ``hi0`` at start), rises by
    ``hi_step`` (to ``hi_max``) whenever, over the episodes that ended in the last
    ``window_iters`` iterations, the FLAT-terrain sprint tracking keeps up: mean achieved vx >=
    mean commanded vx - ``max_deficit`` (the clock's ``sprint_flat_v_sum`` /
    ``sprint_flat_cmd_sum`` / ``sprint_flat_cnt``, sprint envs on the flat column only; spec 6
    v2.4). Rough is capped at 4.5 m/s, so a flat + rough mean (twist ``sprint_v_sum``) reads at
    most 4.38 for a perfect tracker and cannot certify the top of the lane. Then the window
    restarts. The command range is ``sprint_range = (lo, hi)``.

    Every piece of state is an ``_xt_speed*`` attribute, so the runner's curriculum save /
    restore carries it. Logs ``sprint_on_iter``, ``sprint_hi`` and the last closed window's flat
    means ``sprint_win_mean_v`` / ``sprint_win_mean_cmd``.
    """
    term = env.command_manager.get_term(command_name)
    assert term is not None
    it = _iteration(env, steps_per_iter)
    if not hasattr(env, "_xt_speed_sprint_hi"):
        env._xt_speed_sprint_on_iter = torch.tensor(-1.0)
        env._xt_speed_sprint_hi = torch.tensor(float(hi0))
        env._xt_speed_sprint_win_start = 0
        env._xt_speed_sprint_win_v = 0.0
        env._xt_speed_sprint_win_cmd = 0.0
        env._xt_speed_sprint_win_cnt = 0.0
        env._xt_speed_sprint_win_mean = float("nan")
        env._xt_speed_sprint_win_mean_cmd = float("nan")
    if not hasattr(env, "_xt_speed_sprint_win_cmd"):  # curriculum state saved before v2.4
        env._xt_speed_sprint_win_cmd = 0.0
        env._xt_speed_sprint_win_mean_cmd = float("nan")
    on_iter = float(env._xt_speed_sprint_on_iter)
    hi = float(env._xt_speed_sprint_hi)

    if on_iter < 0.0:
        if float(env._xt_speed_cap_x) >= cap_on:
            # Episodes ending now ran with the lane off: the first window starts empty.
            on_iter = float(it)
            env._xt_speed_sprint_on_iter = torch.tensor(on_iter)
            env._xt_speed_sprint_win_start = it
            env._xt_speed_sprint_win_v = env._xt_speed_sprint_win_cmd = env._xt_speed_sprint_win_cnt = 0.0
    else:
        if env_ids.numel() > 0:
            clock = env.command_manager.get_term(clock_name)
            v, c, n = torch.stack((
                clock.metrics["sprint_flat_v_sum"][env_ids].sum(),
                clock.metrics["sprint_flat_cmd_sum"][env_ids].sum(),
                clock.metrics["sprint_flat_cnt"][env_ids].sum(),
            )).tolist()
            env._xt_speed_sprint_win_v += v
            env._xt_speed_sprint_win_cmd += c
            env._xt_speed_sprint_win_cnt += n
        if it - env._xt_speed_sprint_win_start >= window_iters:
            cnt = env._xt_speed_sprint_win_cnt
            mean_v = env._xt_speed_sprint_win_v / cnt if cnt > 0 else float("nan")
            mean_cmd = env._xt_speed_sprint_win_cmd / cnt if cnt > 0 else float("nan")
            env._xt_speed_sprint_win_mean = mean_v
            env._xt_speed_sprint_win_mean_cmd = mean_cmd
            if cnt > 0 and mean_v >= mean_cmd - max_deficit:
                hi = min(hi + hi_step, hi_max)
                env._xt_speed_sprint_hi = torch.tensor(hi)
            env._xt_speed_sprint_win_start = it
            env._xt_speed_sprint_win_v = env._xt_speed_sprint_win_cmd = env._xt_speed_sprint_win_cnt = 0.0

    term.cfg.rel_sprint_envs = float(rel_on) if on_iter >= 0.0 else 0.0
    term.cfg.sprint_range = (float(lo), hi)
    return {
        "sprint_on_iter": torch.tensor(on_iter),
        "sprint_hi": torch.tensor(hi),
        "sprint_win_mean_v": torch.tensor(env._xt_speed_sprint_win_mean),
        "sprint_win_mean_cmd": torch.tensor(env._xt_speed_sprint_win_mean_cmd),
    }


def reward_weight_ramp(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    term_name: str = "sprint_speed",
    w0: float = 0.5,
    w1: float = 1.0,
    span_iters: int = 1000,
    steps_per_iter: int = 24,
) -> dict[str, torch.Tensor]:
    """Reward weight ramped ``w0 -> w1`` over ``span_iters`` iterations from the sprint lane's
    switch-on (``env._xt_speed_sprint_on_iter``, written by :func:`sprint_lane_switch`; ``w0``
    while it is absent or -1). mjlab has no reward-weight curriculum: this writes the reward
    term cfg's ``weight``, which the reward manager reads every step. Logs ``<term>_weight``."""
    del env_ids
    on_iter = float(getattr(env, "_xt_speed_sprint_on_iter", -1.0))
    if on_iter < 0.0:
        w = float(w0)
    else:
        frac = (_iteration(env, steps_per_iter) - on_iter) / max(float(span_iters), 1.0)
        w = float(w0) + (float(w1) - float(w0)) * min(max(frac, 0.0), 1.0)
    env.reward_manager.get_term_cfg(term_name).weight = w
    return {f"{term_name}_weight": torch.tensor(w)}


def terrain_target_caps_from_falls(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | slice,
    command_name: str,
    caps: dict[str, tuple[float, float]],
    step: float = 0.25,
    ref_terrain: str = "flat",
    exam_min_row: dict[str, int] | None = None,
    promote_margin: float = 0.10,
    demote_margin: float = 0.25,
    min_progress: float = 0.8,
    min_progress_by_terrain: dict[str, float] | None = None,
    min_exposure_episodes: float = 20.0,
    min_capped_episodes: float = 5.0,
    episode_steps: int = 1500,
    cooldown_steps: int = 1500,
) -> dict[str, torch.Tensor]:
    """Per-column TARGET speed caps that rise as the fleet earns them (Phase3-Course, Run 2).

    ``caps``: ``{sub-terrain: (lo, hi)}`` [m/s]. Each column's cap in the twist term's
    ``cfg.terrain_target_caps`` (the ||xy|| the rewards score against on that column's tiles,
    see ``XTerraVelocityCommand.target_command``) starts at ``lo``.

    Every statistic comes from the twist term's :class:`TileExam`: per TILE UNDER THE ROBOT,
    not per spawn column (a 5 m/s sprinter crosses ~6 tiles of 24 m in an episode), and only
    on a column's exam rows ``>= exam_min_row[col]`` (default 0; the reference column uses all
    rows). Over the column's current window:

        hazard   h = falls / exposure * episode_steps   (falls per episode of time on the tiles)
        progress r = sum(clip(v_par, -cap, cap)) / sum(cap)   over steps with a capped target

    Falls are terminations (not time-outs) charged to the tile the robot is on when it ends;
    a robot off the grid or with a non-finite state is dropped (Run 1: one NaN poisoned a whole
    column's mean). With ``h_ref`` the reference column's hazard from its last full window:

        raise by ``step`` (<= hi)  if h <= h_ref + promote_margin and r >= min_progress(col)
        lower by ``step`` (>= lo)  if h >  h_ref + demote_margin

    A column is judged once it has ``min_exposure_episodes`` of exposure and
    ``min_capped_episodes`` of capped steps (both x ``episode_steps`` robot-steps) and
    ``cooldown_steps`` env steps have passed since the last evaluation; its window then restarts.
    A column still short of data keeps accumulating and does not hold back the others.

    State: ``env._xt_speed_tcap`` (caps), ``_xt_speed_tcap_last``, ``_xt_speed_tcap_stats`` --
    the ``_xt_speed`` prefix the runner checkpoints. The windows live on the twist term (not
    checkpointed: a resume starts fresh windows).
    """
    term = env.command_manager.get_term(command_name)
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains.keys())
    watched = [n for n in caps if n in names]
    bars = {n: float((min_progress_by_terrain or {}).get(n, min_progress)) for n in watched}
    rows_min = [int((exam_min_row or {}).get(n, 0)) if n in watched else 0 for n in names]

    if not isinstance(getattr(env, "_xt_speed_tcap", None), dict):
        env._xt_speed_tcap = {n: float(caps[n][0]) for n in watched}
    for n in watched:   # a restored or older state may lack a column
        env._xt_speed_tcap.setdefault(n, float(caps[n][0]))
    if not hasattr(env, "_xt_speed_tcap_last"):
        env._xt_speed_tcap_last = 0
    if not isinstance(getattr(env, "_xt_speed_tcap_stats", None), dict):
        env._xt_speed_tcap_stats = {}
    stats = env._xt_speed_tcap_stats

    exam = getattr(term, "tile_exam", None)
    if exam is not None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=exam.sums.device)[env_ids]
        if env_ids.numel() > 0 and env.common_step_counter > 0:
            tiles = term.current_tiles()
            if tiles is not None:
                exam.add_falls(tiles[0][env_ids], tiles[1][env_ids],
                               env.termination_manager.terminated[env_ids])

        if env.common_step_counter - env._xt_speed_tcap_last >= cooldown_steps:
            env._xt_speed_tcap_last = int(env.common_step_counter)
            s = exam.column_sums(rows_min).tolist()     # one host sync
            ep = float(episode_steps)
            judged = []
            if ref_terrain in names:
                w = s[names.index(ref_terrain)]
                if w[exam.STEPS] > 0 and w[exam.STEPS] >= min_exposure_episodes * ep:
                    stats["hazard_ref"] = w[exam.FALLS] / w[exam.STEPS] * ep
                    judged.append(names.index(ref_terrain))
            h_ref = stats.get("hazard_ref")
            for n in watched:
                w = s[names.index(n)]
                if (h_ref is None or w[exam.STEPS] <= 0 or w[exam.CAPPED] <= 0
                        or w[exam.STEPS] < min_exposure_episodes * ep
                        or w[exam.CAPPED] < min_capped_episodes * ep):
                    continue
                h = w[exam.FALLS] / w[exam.STEPS] * ep
                r = w[exam.VPAR] / w[exam.CAP] if w[exam.CAP] > 0 else 0.0
                lo, hi = (float(x) for x in caps[n])
                cap = env._xt_speed_tcap[n]
                if h <= h_ref + promote_margin and r >= bars[n]:
                    cap = min(cap + step, hi)
                elif h > h_ref + demote_margin:
                    cap = max(cap - step, lo)
                env._xt_speed_tcap[n] = cap
                stats[f"hazard/{n}"] = h
                stats[f"progress/{n}"] = r
                judged.append(names.index(n))
            exam.reset_columns(judged)
            stats["_exposure"] = {n: s[names.index(n)][exam.STEPS] / ep for n in names}
            for n in names:   # the windows that restarted read 0
                if names.index(n) in judged:
                    stats["_exposure"][n] = 0.0

    new = {**dict(getattr(term.cfg, "terrain_target_caps", None) or {}), **env._xt_speed_tcap}
    if new != getattr(term.cfg, "terrain_target_caps", None):
        term.cfg.terrain_target_caps = new
        term._tgt_table = None   # XTerraVelocityCommand rebuilds its per-column table lazily
    nan = float("nan")
    expo = stats.get("_exposure", {})
    out: dict[str, torch.Tensor] = {}
    for n in watched:   # last evaluation (nan before the first), so the log keys never change
        out[f"cap/{n}"] = torch.tensor(env._xt_speed_tcap[n])
        out[f"hazard/{n}"] = torch.tensor(float(stats.get(f"hazard/{n}", nan)))
        out[f"progress/{n}"] = torch.tensor(float(stats.get(f"progress/{n}", nan)))
        out[f"exposure/{n}"] = torch.tensor(float(expo.get(n, 0.0)))
    out["hazard_ref"] = torch.tensor(float(stats.get("hazard_ref", nan)))
    return out
