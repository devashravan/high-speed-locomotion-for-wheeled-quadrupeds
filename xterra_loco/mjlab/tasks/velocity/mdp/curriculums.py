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


def speed_from_tracking_stride(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_start: float | None = None,
    abs_err_free_above: float = 3.4,
    max_fall_frac_up_above: float | None = None,
    min_fall_frac_down_above: float | None = None,
    **kwargs,
) -> dict[str, torch.Tensor]:
    """:func:`speed_from_tracking` with a starting cap and a relative-only exam
    past the wheels' rolling limit.

    ``x_start`` (m/s, None = ``x_min``): the cap the run starts from. A warm
    start from a policy that already rolls at ~3.4 m/s would otherwise spend
    ~700 iterations re-climbing from ``x_min`` (curriculum state is not saved in
    checkpoints).

    Above a cap of ``abs_err_free_above`` the absolute-error limits
    (``promote_abs_err``, ``max_abs_err_up``, ``max_abs_err_down``) are switched
    off (Manit's Phase 5 ``speed_from_tracking_rel_above``): past the rolling
    limit a fixed 0.35 m/s bar froze the trot run's cap at 3.8 while the robot
    rolled at ~3.4. Relative-only, the cap settles ~20-25 % above what the
    robot reaches, so the commands keep sitting just past its frontier.

    ``max_fall_frac_up_above`` / ``min_fall_frac_down_above`` (None = keep the
    base bars) replace the fall bars above the same cap: both stride runs froze
    at a 4.7-4.8 cap on ~12 % at-cap falls against the 8 % raise bar, with
    tracking well inside its limit.
    """
    fresh = not hasattr(env, "_xt_speed_cap_x")
    cap = getattr(env, "_xt_speed_cap_x", None)
    if cap is not None and cap > abs_err_free_above:
        kwargs = {**kwargs, "promote_abs_err": 0.0,
                  "max_abs_err_up": None, "max_abs_err_down": None}
        if max_fall_frac_up_above is not None:
            kwargs["max_fall_frac_up"] = max_fall_frac_up_above
        if min_fall_frac_down_above is not None:
            kwargs["min_fall_frac_down"] = min_fall_frac_down_above
    out = speed_from_tracking(env, env_ids, command_name, **kwargs)
    if fresh and x_start is not None:
        cap = min(max(float(x_start), float(kwargs["x_min"])), float(kwargs["x_max"]))
        env._xt_speed_cap_x = cap
        term = env.command_manager.get_term(command_name)
        term.cfg.ranges.lin_vel_x = (-min(kwargs.get("x_reverse", 1.0), cap), cap)
        out["speed_cap_x"] = torch.tensor(cap)
    return out


def _nominal_exam_mask(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    min_friction: float,
    max_payload_kg: float,
    payload_body: str,
    friction_geoms: tuple[str, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(keep mask, added payload [kg], min wheel friction) for ``env_ids``.

    The payload is the base body's per-env mass minus its nominal mass; the
    friction is the smallest sliding friction over ``friction_geoms`` (the
    wheels: with ``priority="1"`` their friction is the contact's)."""
    import mujoco

    robot = env.scene["robot"]
    mj = env.sim.mj_model
    cache = getattr(env, "_xt_exam_ids", None)
    if cache is None:
        bid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, f"robot/{payload_body}")
        if bid < 0:
            bid = int(robot.indexing.body_ids[robot.body_names.index(payload_body)])
        gids = []
        for g in friction_geoms:
            gid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_GEOM, f"robot/{g}")
            if gid < 0:
                gid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_GEOM, g)
            if gid < 0:
                raise KeyError(f"exam filter: geom {g!r} not found")
            gids.append(gid)
        cache = (int(bid), torch.tensor(gids, device=env.device), float(mj.body_mass[bid]))
        env._xt_exam_ids = cache
    bid, gids, m0 = cache
    model = env.sim.model
    mass = model.body_mass
    payload = (mass[env_ids, bid] - m0) if mass.dim() == 2 else torch.zeros(env_ids.numel(), device=env.device)
    fr = model.geom_friction
    if fr.dim() == 3:
        mu = fr[env_ids][:, gids, 0].min(dim=1).values
    else:
        mu = fr[gids, 0].min().expand(env_ids.numel())
    keep = (mu >= min_friction) & (payload <= max_payload_kg)
    return keep, payload, mu


def speed_from_tracking_stride3(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    exam_min_friction: float = 0.5,
    exam_max_payload_kg: float = 10.0,
    payload_body: str = "base",
    friction_geoms: tuple[str, ...] = (
        "FL_wheel_collision", "FR_wheel_collision", "RL_wheel_collision", "RR_wheel_collision",
    ),
    **kwargs,
) -> dict[str, torch.Tensor]:
    """:func:`speed_from_tracking_stride`, examined on representative robots only.

    The speed exam (at-cap tracking and falls) counts only episodes of robots
    with wheel friction >= ``exam_min_friction`` and added payload <=
    ``exam_max_payload_kg``. Training randomisation is unchanged: the low-grip
    and > 10 kg robots still train, they just cannot hold the fleet's cap back
    (stride2 froze at 4.7 m/s on falls that included +11 kg / mu 0.25 robots).
    10 kg itself stays IN the exam: ">= 10 kg payload" is a requirement and the
    10 kg dash is a stability-gate scenario.

    Also logs the at-cap fall fraction of the episodes ending now, by payload
    (< 5, 5-10, > 10 kg) and friction (< 0.5, >= 0.5) bucket, over every column.
    """
    out: dict[str, torch.Tensor] = {}
    if env_ids.numel() > 0 and env.common_step_counter > 0:
        keep, payload, mu = _nominal_exam_mask(
            env, env_ids, exam_min_friction, exam_max_payload_kg, payload_body, friction_geoms,
        )
        term = env.command_manager.get_term(command_name)
        in_band = term.metrics["band_x_cnt"][env_ids] > 0
        fell = env.termination_manager.terminated[env_ids]
        for tag, m in (("pl_lt5", payload < 5.0), ("pl_5to10", (payload >= 5.0) & (payload <= 10.0)),
                       ("pl_gt10", payload > 10.0), ("mu_lt0p5", mu < 0.5), ("mu_ge0p5", mu >= 0.5)):
            sel = m & in_band
            if bool(sel.any()):
                out[f"fall_frac_{tag}"] = fell[sel].float().mean()
        exam_ids = env_ids[keep]
    else:
        exam_ids = env_ids
    res = speed_from_tracking_stride(env, exam_ids, command_name, **kwargs)
    res.update(out)
    if hasattr(env, "_xt_push_relax"):
        res["push_relax"] = torch.tensor(float(env._xt_push_relax))
    return res



def adaptive_penalty_weights(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    terms: dict[str, dict],
    start_step: int,
    ramp_steps: int,
    period_steps: int,
    eta: float = 0.2,
    mult_max: float = 10.0,
) -> dict[str, torch.Tensor]:
    """Phase schedule + dual ascent for terms wrapped in ``rewards.adaptive_scaled``.

    ``ramp`` goes 0 -> 1 between ``start_step`` and ``start_step + ramp_steps``
    (env steps, ``common_step_counter``). Per term ``key -> spec``:

    * ``always_on`` (default False): the term already runs before the phase
      (e.g. ``calf_end_stop``): ``mult = 1 + ramp (dual - 1)``; otherwise
      ``mult = ramp * dual`` (off before the phase).
    * ``adaptive`` (default True): every ``period_steps`` once the phase has
      started, ``dual <- clip(dual * exp(eta (rate - target) / target), 1,
      mult_max)``, where ``rate`` is the running mean of the raw value since the
      last update and ``target = target_frac x`` the rate measured at the first
      update of the phase (relative, so no units to guess). ``adaptive=False``
      keeps ``dual = 1`` (a plain scheduled term).

    Logged as ``Curriculum/<name>/<key>_mult`` and ``<key>_rate``. Not restored
    on ``--resume`` (state on the env, not in the checkpoint)."""
    del env_ids
    from xterra_loco.mjlab.tasks.velocity.mdp.rewards import adaptive_state

    step = int(env.common_step_counter)
    ramp = min(max((step - start_step) / max(ramp_steps, 1), 0.0), 1.0)
    out: dict[str, torch.Tensor] = {"ramp": torch.tensor(ramp)}
    for key, spec in terms.items():
        st = adaptive_state(env, key)
        if (step - st["last"] >= period_steps) and st["cnt"] > 0:
            rate = float(st["sum"]) / st["cnt"]
            st["sum"] = torch.zeros((), device=env.device)
            st["cnt"] = 0
            st["last"] = step
            st["rate"] = rate
            if ramp > 0.0 and spec.get("adaptive", True):
                if st["ref"] is None:
                    st["ref"] = max(rate, 1e-6)
                target = max(float(spec.get("target_frac", 0.5)) * st["ref"], 1e-9)
                st["dual"] = min(max(st["dual"] * math.exp(eta * (rate - target) / target), 1.0), mult_max)
        dual = float(st["dual"])
        st["mult"] = (1.0 + ramp * (dual - 1.0)) if spec.get("always_on", False) else ramp * dual
        out[f"{key}_mult"] = torch.tensor(st["mult"])
        out[f"{key}_rate"] = torch.tensor(st["rate"])
    return out


def terrain_target_speed_caps(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    step: float = 0.25,
    period_steps: int = 1200,
    min_steps: int = 2000,
    min_ends: int = 20,
    ratio_up: float = 0.8,
    fall_up: float = 0.05,
    fall_down: float = 0.15,
) -> dict[str, torch.Tensor]:
    """Per-column speed caps of a ``TerrainTargetVelocityCommand`` (grid
    curriculum over speed x terrain, literature review #20).

    Over each ``period_steps`` window, per capped column: ``ratio`` = mean
    forward speed / capped target over the steps where the stick was above
    the cap (collected by the command term), ``fall`` = share of the episodes
    ending on that column that fell (``termination_manager.terminated``).

    * raise the cap by ``step`` when ``fall <= fall_up`` and ``ratio >= ratio_up``
      (it keeps up with the cap without falling);
    * lower it by ``step`` when ``fall > fall_down``;

    with at least ``min_steps`` clipped steps / ``min_ends`` episode ends in the
    window; caps stay inside ``[start, max]`` of the term's cfg. Logged as
    ``cap/<column>``, ``fall/<column>``, ``ratio/<column>``."""
    term = env.command_manager.get_term(command_name)
    term._resolve_grid()
    if term.caps is None:
        return {}
    st = getattr(env, "_xt_cap_curriculum", None)
    n = term.caps.numel()
    if st is None:
        st = {"ends": torch.zeros(n, device=env.device), "falls": torch.zeros(n, device=env.device),
              "last": int(env.common_step_counter), "fall": {}, "ratio": {}}
        env._xt_cap_curriculum = st
    # The curriculum runs before the reset: count the episodes ending now on
    # each column (term.col is the column under the robot at its last step).
    if env_ids is not None and env_ids.numel() > 0 and env.common_step_counter > 0:
        col = term.col[env_ids]
        ok = col >= 0
        fell = env.termination_manager.terminated[env_ids].float()
        st["ends"].index_add_(0, col[ok], torch.ones_like(fell[ok]))
        st["falls"].index_add_(0, col[ok], fell[ok])
    return _cap_curriculum_step(env, term, st, step, period_steps, min_steps, min_ends, ratio_up,
                                fall_up, fall_down)


def _cap_curriculum_step(env, term, st, step, period_steps, min_steps, min_ends, ratio_up,
                         fall_up, fall_down) -> dict[str, torch.Tensor]:
    now = int(env.common_step_counter)
    if now - st["last"] >= period_steps:
        st["last"] = now
        for name, (lo, hi) in term.cfg.caps.items():
            i = term.col_names.index(name)
            steps, ends = float(term.stat_steps[i]), float(st["ends"][i])
            if steps < min_steps or ends < min_ends:
                continue
            ratio = float(term.stat_ratio[i]) / steps
            fall = float(st["falls"][i]) / ends
            st["ratio"][name], st["fall"][name] = ratio, fall
            cap = float(term.caps[i])
            if fall <= fall_up and ratio >= ratio_up:
                cap += step
            elif fall > fall_down:
                cap -= step
            term.caps[i] = min(max(cap, float(lo)), float(hi))
            term.stat_steps[i] = 0.0
            term.stat_ratio[i] = 0.0
            st["ends"][i] = 0.0
            st["falls"][i] = 0.0
    out = {}
    for name in term.cfg.caps:
        i = term.col_names.index(name)
        out[f"cap/{name}"] = term.caps[i].detach().clone()
        if name in st["fall"]:
            out[f"fall/{name}"] = torch.tensor(st["fall"][name])
            out[f"ratio/{name}"] = torch.tensor(st["ratio"][name])
    return out


def speed_envelope_follow(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    target_name: str | None = None,
    start_hi: float = 6.9,
    max_hi: float = 9.0,
    margin: float = 0.6,
    evaldash_width: float = 0.6,
    rough_columns: tuple[str, ...] = (),
    ema: float = 0.05,
    period_steps: int = 1200,
    min_samples: int = 200,
    fall_max: float = 0.12,
    straight_wz: float = 0.05,
    columns: tuple[str, ...] = ("flat",),
    max_payload_kg: float = 10.0,
    min_friction: float = 0.0,
) -> dict[str, torch.Tensor]:
    """The forward envelope follows the speed the robot actually reaches:
    adaptive command scheduling on the TOP of the envelope (literature review
    #20, BP2: commands are drawn near the current velocity and the envelope
    is widened in stages).

    Every call, over the envs on a straight dash (``is_dash_episode``, |wz cmd|
    < ``straight_wz``) past the launch window whose command is within 1 m/s
    of the envelope top, on one of ``columns`` (flat: rough-column dashes are
    paid to slow down and would hold the top back) and carrying at most
    ``max_payload_kg`` (``env._xt_payload_kg`` when present) and, when
    ``min_friction`` > 0, on wheels with at least that sliding friction: their
    mean forward body speed updates an EMA ``v_top``. (Sprint9 measured over
    every robot up to 10 kg / friction 0.25 and read 4.1-4.7 m/s while the
    nominal robot ran 6.1: the top never rose.) Every ``period_steps`` env steps, if the speed exam's at-cap
    fall share (``env._xt_speed_fall_frac``) is below ``fall_max`` (or not yet
    measured), the envelope top becomes ``hi = clip(max(hi, v_top + margin),
    start_hi, max_hi)`` (never lowered), and is written to

    * ``dash_range[1]``, ``cruise_range[1]``, ``step_range_hi[1]``;
    * ``evaldash_range = (hi - evaldash_width, hi)``;
    * ``dash_terrain_ranges[c][1]`` for ``c`` in ``rough_columns`` (full stick on
      rough ground; ``target_name``'s per-column reward caps keep the PAY at
      what the terrain allows);
    * the cruise lane's bin table is resized to the new range.

    So the stick is never far above what the robot can do (sprint4-7: an
    envelope 1+ m/s above the ceiling meant "flat out" for half the commands)
    and never below it (sprint8: a 6.6 cap stopped the speed at 6.4).
    Logged as ``envelope_hi`` and ``envelope_v_top``."""
    term = env.command_manager.get_term(command_name)
    cfg = term.cfg
    st = getattr(env, "_xt_envelope", None)
    if st is None:
        st = {"hi": float(start_hi), "v_top": float("nan"), "last": int(env.common_step_counter), "n": 0}
        env._xt_envelope = st
        _set_envelope(term, st["hi"], evaldash_width, rough_columns)

    hi = st["hi"]
    dash = getattr(term, "is_dash_episode", None)
    if dash is not None:
        t = env.episode_length_buf.float() * env.step_dt
        cmd = term.command
        sel = dash & (cmd[:, 2].abs() < straight_wz) & (cmd[:, 0] >= hi - 1.0)
        sel &= t > float(getattr(cfg, "launch_window_s", 0.0))
        if columns and hasattr(term, "_column_mask"):
            sel &= term._column_mask(torch.arange(sel.numel(), device=sel.device), tuple(columns))
        pl = getattr(env, "_xt_payload_kg", None)
        if pl is not None:
            sel &= pl <= float(max_payload_kg)
        if min_friction > 0.0:
            ids_all = torch.arange(sel.numel(), device=sel.device)
            keep, _pl, _mu = _nominal_exam_mask(
                env, ids_all, float(min_friction), float(max_payload_kg), "base",
                ("FL_wheel_collision", "FR_wheel_collision", "RL_wheel_collision", "RR_wheel_collision"))
            sel &= keep
        k = int(sel.sum())
        if k > 0:
            v = float(term.robot.data.root_link_lin_vel_b[sel, 0].mean())
            st["v_top"] = v if st["v_top"] != st["v_top"] else (1.0 - ema) * st["v_top"] + ema * v
            st["n"] += k

    now = int(env.common_step_counter)
    if now - st["last"] >= int(period_steps) and st["n"] >= int(min_samples) and st["v_top"] == st["v_top"]:
        ff = getattr(env, "_xt_speed_fall_frac", float("nan"))
        if not (ff == ff) or ff < fall_max:
            new_hi = min(max(hi, st["v_top"] + margin), float(max_hi))
            if new_hi > hi + 1e-6:
                st["hi"] = new_hi
                _set_envelope(term, new_hi, evaldash_width, rough_columns)
        st["last"] = now
        st["n"] = 0
    dev = env.device
    return {"envelope_hi": torch.tensor(st["hi"], device=dev),
            "envelope_v_top": torch.tensor(st["v_top"] if st["v_top"] == st["v_top"] else 0.0, device=dev)}


def speed_envelope_ratio(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    start_hi: float = 7.8,
    max_hi: float = 9.5,
    step: float = 0.2,
    ratio_up: float = 0.83,
    band: float = 0.5,
    evaldash_width: float = 0.6,
    rough_columns: tuple[str, ...] = (),
    ema: float = 0.05,
    period_steps: int = 2400,
    min_samples: int = 200,
    fall_max: float = 0.30,
    straight_wz: float = 0.05,
    columns: tuple[str, ...] = ("flat",),
    max_payload_kg: float = 2.0,
    min_friction: float = 0.5,
    lane_fracs: tuple[float, ...] | None = None,
    lanes: tuple[int, ...] = (0,),
) -> dict[str, torch.Tensor]:
    """The forward envelope rises while the robot keeps up with it, judged as a
    RATIO measured in the training world.

    With ``lane_fracs`` (Robust7.7), only envs of ``lanes``
    (``domain_randomization.lane_index``) are measured, so the harder worlds
    of the robustness lanes do not hold the envelope down.

    :func:`speed_envelope_follow` compared an absolute training speed with the
    envelope: in training (pushes, latency, motor and friction DR, mixed
    commands, overspeed charged above 1.02 x command) the at-cap speed reads
    ~1.3 m/s below the clean stand-in (Speed3: ``envelope_v_top`` 6.2 while
    ``model_500`` holds 7.6 m/s at an 8 command), so ``v_top + margin`` never
    reached the 7.8 start and the envelope froze.

    Here the same samples give both sides, so the DR offset cancels. Every
    call, over the envs on a straight dash (``is_dash_episode``, |wz cmd| <
    ``straight_wz``) past the launch window whose command is within ``band``
    of the envelope top, on ``columns``, with at most ``max_payload_kg`` and
    wheel friction >= ``min_friction``: EMA of ``r = mean(v_x) / mean(cmd_x)``.
    Every ``period_steps`` env steps, if ``r >= ratio_up`` and the at-cap fall
    share (``env._xt_speed_fall_frac``) is below ``fall_max`` (or not yet
    measured), the top rises by ``step`` (to ``max_hi``) through
    :func:`_set_envelope`; otherwise it holds. Never lowered; a runaway like
    Speed2's (envelope 9.2 vs 7.4 reached) cannot happen because the ratio
    drops as soon as the robot stops following. Logged as ``envelope_hi``,
    ``envelope_ratio``, ``envelope_v``, ``envelope_cmd``."""
    term = env.command_manager.get_term(command_name)
    cfg = term.cfg
    st = getattr(env, "_xt_envelope", None)
    if st is None:
        st = {"hi": float(start_hi), "r": float("nan"), "v": float("nan"), "c": float("nan"),
              "last": int(env.common_step_counter), "n": 0}
        env._xt_envelope = st
        _set_envelope(term, st["hi"], evaldash_width, rough_columns)

    hi = st["hi"]
    dash = getattr(term, "is_dash_episode", None)
    if dash is not None:
        t = env.episode_length_buf.float() * env.step_dt
        cmd = term.command
        sel = dash & (cmd[:, 2].abs() < straight_wz) & (cmd[:, 0] >= hi - band)
        sel &= t > float(getattr(cfg, "launch_window_s", 0.0))
        if columns and hasattr(term, "_column_mask"):
            sel &= term._column_mask(torch.arange(sel.numel(), device=sel.device), tuple(columns))
        pl = getattr(env, "_xt_payload_kg", None)
        if pl is not None:
            sel &= pl <= float(max_payload_kg)
        if lane_fracs is not None:
            from .domain_randomization import lane_index

            lane = lane_index(env, tuple(lane_fracs))
            in_lane = torch.zeros_like(sel)
            for k in lanes:
                in_lane |= lane == int(k)
            sel &= in_lane
        if min_friction > 0.0:
            ids_all = torch.arange(sel.numel(), device=sel.device)
            keep, _pl, _mu = _nominal_exam_mask(
                env, ids_all, float(min_friction), float(max_payload_kg), "base",
                ("FL_wheel_collision", "FR_wheel_collision", "RL_wheel_collision", "RR_wheel_collision"))
            sel &= keep
        k = int(sel.sum())
        if k > 0:
            v = float(term.robot.data.root_link_lin_vel_b[sel, 0].mean())
            c = float(cmd[sel, 0].mean())
            r = v / max(c, 1e-3)
            if st["r"] != st["r"]:
                st["r"], st["v"], st["c"] = r, v, c
            else:
                st["r"] = (1.0 - ema) * st["r"] + ema * r
                st["v"] = (1.0 - ema) * st["v"] + ema * v
                st["c"] = (1.0 - ema) * st["c"] + ema * c
            st["n"] += k

    now = int(env.common_step_counter)
    if now - st["last"] >= int(period_steps) and st["n"] >= int(min_samples) and st["r"] == st["r"]:
        ff = getattr(env, "_xt_speed_fall_frac", float("nan"))
        if (not (ff == ff) or ff < fall_max) and st["r"] >= ratio_up:
            new_hi = min(hi + float(step), float(max_hi))
            if new_hi > hi + 1e-6:
                st["hi"] = new_hi
                _set_envelope(term, new_hi, evaldash_width, rough_columns)
        st["last"] = now
        st["n"] = 0
    dev = env.device
    z = lambda x: torch.tensor(x if x == x else 0.0, device=dev)  # noqa: E731
    return {"envelope_hi": torch.tensor(st["hi"], device=dev), "envelope_ratio": z(st["r"]),
            "envelope_v": z(st["v"]), "envelope_cmd": z(st["c"])}


def _set_envelope(term, hi: float, evaldash_width: float, rough_columns: tuple[str, ...]) -> None:
    """Write the envelope top ``hi`` into a sprint-6+ twist command's lanes."""
    cfg = term.cfg
    cfg.dash_range = (float(cfg.dash_range[0]), hi)
    if getattr(cfg, "evaldash_range", None) is not None:
        cfg.evaldash_range = (max(hi - evaldash_width, float(cfg.dash_range[0])), hi)
    if getattr(cfg, "step_range_hi", None) is not None:
        cfg.step_range_hi = (float(cfg.step_range_hi[0]), hi)
    if getattr(cfg, "cruise_range", None) is not None:
        lo = float(cfg.cruise_range[0])
        cfg.cruise_range = (lo, hi)
        n_bins = max(int(round((hi - lo) / float(cfg.cruise_bin))), 1)
        old = getattr(term, "cruise_badness", None)
        if old is not None and old.numel() != n_bins:
            # New top bins start as "bad" (unseen): the bin weights favour them.
            new = torch.ones(n_bins, device=old.device) * float(old.max())
            new[: min(old.numel(), n_bins)] = old[: min(old.numel(), n_bins)]
            term.cruise_badness = new
            term.n_cruise_bins = n_bins
    if rough_columns and getattr(cfg, "dash_terrain_ranges", None) is not None:
        ranges = dict(cfg.dash_terrain_ranges)
        for c in rough_columns:
            if c in ranges:
                ranges[c] = (float(ranges[c][0]), hi)
        cfg.dash_terrain_ranges = ranges


def speed_envelope_schedule(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    start_hi: float = 6.8,
    max_hi: float = 9.5,
    step: float = 0.2,
    period_steps: int = 2400,
    fall_max: float = 0.15,
    evaldash_width: float = 0.6,
    rough_columns: tuple[str, ...] = (),
) -> dict[str, torch.Tensor]:
    """The forward envelope top on a FIXED schedule: ``+step`` every
    ``period_steps`` env steps, from ``start_hi`` to ``max_hi``, paused while
    the speed exam's at-cap fall share (``env._xt_speed_fall_frac``) is at or
    above ``fall_max``. Written to the same lanes as
    :func:`speed_envelope_follow` (dash, eval dash, step-high, cruise, rough
    dash). The speed probe uses it so the stick ALWAYS asks for more than the
    robot can do, whatever the measured speed: the run then shows the policy's
    real ceiling instead of a ceiling set by the curriculum. Logged as
    ``envelope_hi``."""
    term = env.command_manager.get_term(command_name)
    st = getattr(env, "_xt_envelope", None)
    if st is None:
        st = {"hi": float(start_hi), "last": int(env.common_step_counter)}
        env._xt_envelope = st
        _set_envelope(term, st["hi"], evaldash_width, rough_columns)
    now = int(env.common_step_counter)
    if now - st["last"] >= int(period_steps):
        st["last"] = now
        ff = getattr(env, "_xt_speed_fall_frac", float("nan"))
        if (not (ff == ff) or ff < fall_max) and st["hi"] < float(max_hi) - 1e-6:
            st["hi"] = min(st["hi"] + float(step), float(max_hi))
            _set_envelope(term, st["hi"], evaldash_width, rough_columns)
    return {"envelope_hi": torch.tensor(st["hi"], device=env.device)}



def robust_lanes(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    lane_fracs: tuple[float, ...],
    lanes: tuple[int, ...],
    lane_names: tuple[str, ...],
    command_name: str = "twist_target",
    period_steps: int = 1200,
    min_ends: int = 50,
    sev_start: float = 0.0,
    sev_step: float = 0.1,
    sev_fall_up: float = 0.08,
    sev_fall_down: float = 0.20,
    cap_step: float = 0.25,
    cap_min_steps: int = 2000,
    cap_ratio_up: float = 0.85,
    cap_fall_up: float = 0.05,
    cap_fall_down: float = 0.15,
    ref_lane: int | None = None,
) -> dict[str, torch.Tensor]:
    """Robust7.7: severity and reward-side speed cap of each robustness lane.

    ``ref_lane`` (Robust2): when set, every fall threshold is RELATIVE to that
    lane's fall share in the same window (``fall_up`` -> ``ref + fall_up``).
    Robust7.7 used absolute thresholds (8 % / 20 %) against a base termination
    share of 25-40 % in every lane of the Speed6 world, so no severity ever
    left 0 (docs/doc.md section 52.2). The reference lane needs ``min_ends``
    ends in the window too; until then nothing moves.

    Every call (before the reset of ``env_ids``) counts, per lane, the episodes
    ending now and those that fell (``termination_manager.terminated``: not a
    time-out). Every ``period_steps`` env steps, for each lane in ``lanes``
    with at least ``min_ends`` episode ends in the window, ``fall`` = falls /
    ends and:

    * severity (``env._xt_lane_sev``, read by the lane events in
      ``domain_randomization``) ``+= sev_step`` when ``fall <= sev_fall_up``,
      ``-= sev_step`` when ``fall > sev_fall_down``, kept in [0, 1]: each
      lane's world gets harder only while that lane stays on its feet
      (success-gated, one axis per lane);
    * the lane's speed cap on the ``LaneTargetVelocityCommand``
      (``command_name``), when it has one: ``+= cap_step`` when the lane keeps
      up with it (``ratio >= cap_ratio_up`` over ``cap_min_steps`` clipped
      steps) and ``fall <= cap_fall_up``, ``-= cap_step`` when
      ``fall > cap_fall_down``, kept in the cfg's ``[start, max]``.

    Logged as ``sev/<name>``, ``fall/<name>``, ``cap/<name>``, ``ratio/<name>``."""
    from .domain_randomization import lane_index, lane_severity

    n = len(lane_fracs)
    lane = lane_index(env, tuple(lane_fracs))
    sev = lane_severity(env, n)
    term = env.command_manager.get_term(command_name)
    caps_cfg = {int(k): v for k, v in (getattr(term.cfg, "lane_caps", {}) or {}).items()}
    st = getattr(env, "_xt_robust_lanes", None)
    if st is None:
        for k in lanes:
            sev[int(k)] = float(sev_start)
        st = {"ends": torch.zeros(n, device=env.device), "falls": torch.zeros(n, device=env.device),
              "last": int(env.common_step_counter), "fall": {}, "ratio": {}}
        env._xt_robust_lanes = st
    if env_ids is not None and env_ids.numel() > 0 and env.common_step_counter > 0:
        ln = lane[env_ids]
        fell = env.termination_manager.terminated[env_ids].float()
        st["ends"].index_add_(0, ln, torch.ones_like(fell))
        st["falls"].index_add_(0, ln, fell)
    now = int(env.common_step_counter)
    if now - st["last"] >= int(period_steps):
        st["last"] = now
        ref = 0.0
        if ref_lane is not None:
            r = int(ref_lane)
            r_ends = float(st["ends"][r])
            ref = float(st["falls"][r]) / r_ends if r_ends >= min_ends else float("nan")
            st["ref_fall"] = ref
            st["ends"][r] = 0.0
            st["falls"][r] = 0.0
        for k in lanes:
            k = int(k)
            ends = float(st["ends"][k])
            if ends < min_ends or ref != ref:          # ref NaN: reference lane not measured yet
                continue
            fall = float(st["falls"][k]) / ends
            st["fall"][k] = fall
            s = float(sev[k])
            if fall <= ref + sev_fall_up:
                s += sev_step
            elif fall > ref + sev_fall_down:
                s -= sev_step
            sev[k] = min(max(s, 0.0), 1.0)
            if k in caps_cfg and hasattr(term, "lane_caps"):
                lo, hi = caps_cfg[k]
                steps = float(term.lane_stat_steps[k])
                cap = float(term.lane_caps[k])
                if steps >= cap_min_steps:
                    ratio = float(term.lane_stat_ratio[k]) / steps
                    st["ratio"][k] = ratio
                    if fall <= ref + cap_fall_up and ratio >= cap_ratio_up:
                        cap += cap_step
                    elif fall > ref + cap_fall_down:
                        cap -= cap_step
                elif fall > ref + cap_fall_down:
                    cap -= cap_step
                term.lane_caps[k] = min(max(cap, float(lo)), float(hi))
                term.lane_stat_steps[k] = 0.0
                term.lane_stat_ratio[k] = 0.0
            st["ends"][k] = 0.0
            st["falls"][k] = 0.0
    out: dict[str, torch.Tensor] = {}
    if ref_lane is not None and "ref_fall" in st and st["ref_fall"] == st["ref_fall"]:
        out[f"fall/{lane_names[int(ref_lane)]}"] = torch.tensor(st["ref_fall"])
    for k in lanes:
        k = int(k)
        name = lane_names[k]
        out[f"sev/{name}"] = sev[k].detach().clone()
        if k in st["fall"]:
            out[f"fall/{name}"] = torch.tensor(st["fall"][k])
        if k in caps_cfg and hasattr(term, "lane_caps"):
            out[f"cap/{name}"] = term.lane_caps[k].detach().clone()
            if k in st["ratio"]:
                out[f"ratio/{name}"] = torch.tensor(st["ratio"][k])
    return out
