"""Tracking-gated speed cap and command-relative terrain promotion.

Both curriculum functions follow mjlab's ``CurriculumTermCfg`` signature
``func(env, env_ids, **params)``. mjlab 1.5.3 calls them from
``ManagerBasedRlEnv._reset_idx`` BEFORE the reward, command and termination
managers reset, so for the envs in ``env_ids`` they still see the finished
episode's reward sums, command metrics and ``env.reset_terminated``.

Speed cap (legged_gym ``update_command_curriculum`` / Margolis et al. RSS 2022,
with the review fixes):

* Only at-cap episodes count. With ``hold_atcap_episode`` on the command term
  they are chosen at episode start and keep one command for the whole episode.
* Each episode is tagged at its start with the cap version and start step
  (``tag_episode_start``). A finished episode is pooled only if its version is
  the current one, so a pool never mixes caps.
* Pooled episodes go into start-time buckets of ``interval`` steps. A bucket is
  counted only once every episode that started in it must have ended
  (``(j + 1) * interval + max_episode_length <= check``), so early falls are not
  over-represented. Mature buckets keep adding up across checks until
  ``min_episodes`` is reached.
* The cap is changed only at fixed ``common_step_counter`` boundaries and is
  the same for every env; envs pick it up at their next command resample.

Env attributes named ``_xt_speed_*`` are saved and restored by the runner on
``--resume``; everything per-env or transient is named ``_xt_ep_*`` /
``_xt_cmd_cap`` so it is never restored over the fresh episodes of a resumed
process.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

PROGRESS_KEY = "progress_along_cmd"
CMD_DIST_KEY = "cmd_dist"
# Per-episode at-cap speed error, accumulated by the command term when its
# ``track_atcap_err`` flag is on (after ``atcap_settle_s`` of each episode).
ATCAP_ERR_KEY = "atcap_abs_err_sum"
ATCAP_STEPS_KEY = "atcap_err_steps"
# Per-episode |yaw rate| over the same settled at-cap steps (``track_atcap_yaw``
# on the command term); the opt-in heading-hold gate reads it.
ATCAP_YAW_KEY = "atcap_abs_yaw_sum"

_RING = 8  # live (not yet mature) buckets; at most 3 with interval = episode length


# --------------------------------------------------------------- progress --
def accumulate_progress(
    metrics: dict[str, torch.Tensor],
    v_xy: torch.Tensor,
    cmd_xy: torch.Tensor,
    dt: float,
    threshold: float = 0.1,
) -> None:
    """``progress += clip(v . c_hat, 0, |c|) dt`` and ``cmd_dist += |c| dt``.

    Both vectors are body-frame; the dot product equals the world-frame one
    because both are rotated by the same yaw. Clipping at ``|c|`` means going
    faster than commanded cannot buy promotion, so ``progress / cmd_dist`` is
    the fraction of the commanded distance delivered.
    """
    mag = torch.norm(cmd_xy, dim=1)
    moving = mag > threshold
    c_hat = cmd_xy / mag.clamp(min=1e-6).unsqueeze(1)
    along = torch.minimum(torch.sum(v_xy * c_hat, dim=1).clamp(min=0.0), mag)
    zero = torch.zeros_like(mag)
    metrics[PROGRESS_KEY] += torch.where(moving, along * dt, zero)
    metrics[CMD_DIST_KEY] += torch.where(moving, mag * dt, zero)


# ------------------------------------------------------------ episode tags --
def _all_ids(env, env_ids) -> torch.Tensor:
    if torch.is_tensor(env_ids):
        return env_ids
    return torch.arange(env.num_envs, device=env.device)


def _ensure_tags(env) -> None:
    buf = getattr(env, "_xt_ep_version", None)
    if buf is not None and buf.shape[0] == env.num_envs:
        return
    n, dev = env.num_envs, env.device
    env._xt_ep_version = torch.full((n,), -1, dtype=torch.long, device=dev)
    env._xt_ep_start_step = torch.zeros(n, dtype=torch.long, device=dev)
    env._xt_ep_at_cap = torch.zeros(n, dtype=torch.bool, device=dev)
    env._xt_ep_cap = torch.zeros(n, device=dev)
    env._xt_ep_cmd_x = torch.zeros(n, device=dev)
    env._xt_ep_col = torch.full((n,), -1, dtype=torch.long, device=dev)  # terrain column at episode start
    env._xt_cmd_cap = torch.zeros(n, device=dev)


def tag_episode_start(env, env_ids, at_cap: torch.Tensor, cmd_x: torch.Tensor, cap: float) -> None:
    """Record, for episodes starting now, the cap version and what they were asked."""
    _ensure_tags(env)
    ids = _all_ids(env, env_ids)
    env._xt_ep_version[ids] = int(getattr(env, "_xt_speed_version", 0))
    env._xt_ep_start_step[ids] = int(env.common_step_counter)
    env._xt_ep_at_cap[ids] = at_cap
    env._xt_ep_cap[ids] = float(cap)
    env._xt_ep_cmd_x[ids] = cmd_x
    # Terrain column the episode is spawned in, recorded NOW so a later level
    # change cannot reclassify it (-1 when the scene has no generated terrain).
    types = getattr(getattr(getattr(env, "scene", None), "terrain", None), "terrain_types", None)
    env._xt_ep_col[ids] = types[ids].long() if types is not None else -1


def tag_command_cap(env, env_ids, cap: float) -> None:
    """Record the cap each env's CURRENT command was drawn under (every resample)."""
    _ensure_tags(env)
    env._xt_cmd_cap[_all_ids(env, env_ids)] = float(cap)


def command_cap(env, floor: float = 0.0) -> torch.Tensor:
    """Per-env cap the current command was drawn under, floored at ``floor``.

    The floor keeps the reward width at the base task's value while the cap is
    below it: lateral commands (up to 1 m/s) do not shrink with the x cap, so a
    width of ``ratio * cap`` would be tighter than the base task for them.
    """
    cap = getattr(env, "_xt_cmd_cap", None)
    if cap is None:
        raise RuntimeError(
            "per-command reward width needs the twist command's track_episodes=True "
            "(no _xt_cmd_cap on the env)"
        )
    return cap.clamp(min=floor)


def percmd_std(mag: torch.Tensor, k: float, std_min: float, std_max: torch.Tensor) -> torch.Tensor:
    """``clip(k |cmd|, std_min, std_max)`` with a per-env tensor ``std_max``.

    ``torch.clamp`` rejects a float min with a tensor max, hence the two steps.
    ``std_max`` is floored at ``std_min`` so the order is always valid.
    """
    return torch.minimum(torch.clamp(k * mag, min=std_min), torch.clamp(std_max, min=std_min))


# ------------------------------------------------------------- speed cap --
@dataclass
class SpeedCurriculumParams:
    cap_init: float = 0.5
    cap_min: float = 0.5
    cap_max: float = 4.0
    cap_step: float = 0.25
    reverse_max: float = 1.0  # reverse edge = -min(cap, reverse_max)
    promote_track: float = 0.8  # legged_gym's 0.8 of the tracking maximum
    demote_track: float = 0.6
    max_fall_rate: float = 0.05
    min_episodes: int = 200
    interval_steps: int = 0  # 0 -> env.max_episode_length
    reward_term: str = "track_lin_vel_x"
    progress_term: str = "directional_progress"
    progress_rate_floor: float = 3.0
    track_std_ratio: float = 0.4  # logged only; the reward reads its own ratio
    # Opt-in (defaults keep the original decision rule):
    exam_terrains: tuple[str, ...] = ()  # only episodes SPAWNED in these columns count; () = all
    max_abs_err_up: float | None = None  # also require mean |cmd_x - v_x| [m/s] below this to raise
    max_hold_yaw_up: float | None = None  # also require mean |yaw rate| [rad/s] over the dash below this
    cap_override: float | None = None  # set the cap ONCE when this task first runs (e.g. on a resume)
    max_fall_rate_down: float | None = None  # also LOWER the cap when the exam fall rate is above this
    max_abs_err_down: float | None = None  # also LOWER the cap when mean |cmd_x - v_x| [m/s] is above this


def _init_speed_state(env, p: SpeedCurriculumParams, interval: int) -> None:
    if getattr(env, "_xt_speed_cap", None) is None:
        env._xt_speed_cap = float(p.cap_init)
        env._xt_speed_version = 0
        env._xt_speed_next_check = int(env.common_step_counter) + interval
        env._xt_speed_cap_hwm = float(p.cap_init)
        env._xt_speed_last_track = 0.0
        env._xt_speed_last_fall_rate = 0.0
        env._xt_speed_last_n = 0.0
        env._xt_speed_changes = 0
        env._xt_speed_last_abs_err = float("nan")


def _clear_pool(env, counter: int, interval: int, valid_from: int) -> None:
    # [n, sum_track, falls, sum_abs_err, n_with_abs_err, sum_abs_yaw, n_with_abs_yaw]
    env._xt_ep_ring = torch.zeros(_RING, 7, device=env.device)
    env._xt_ep_acc = torch.zeros(7, device=env.device)
    env._xt_ep_fold_upto = counter // interval - 1
    env._xt_ep_ring_version = int(env._xt_speed_version)
    env._xt_ep_valid_from = int(valid_from)
    env._xt_ep_last_counter = counter
    env._xt_ep_pending = 0.0
    env._xt_ep_eligible = 0.0


def _apply_cap(env, command_name: str, p: SpeedCurriculumParams) -> float:
    cap = float(env._xt_speed_cap)
    term = env.command_manager.get_term(command_name)
    term.cfg.ranges.lin_vel_x = (-min(cap, p.reverse_max), cap)
    env._xt_speed_cap_hwm = max(float(env._xt_speed_cap_hwm), cap)
    rate = max(p.progress_rate_floor, float(env._xt_speed_cap_hwm))
    try:
        pcfg = env.reward_manager.get_term_cfg(p.progress_term)
    except ValueError:
        return rate
    if pcfg.params.get("max_progress_rate") != rate:
        # Only ever rises (hwm): loosening a clip never tightens a running episode.
        pcfg.params = {**pcfg.params, "max_progress_rate": rate}
    return rate


def _exam_columns(env, names: tuple[str, ...]) -> torch.Tensor | None:
    """Column ids of the named sub-terrains (curriculum mode: one column per
    sub-terrain, in ``sub_terrains`` order). None = no column filter."""
    if not names:
        return None
    cached = getattr(env, "_xt_ep_exam_cols", None)
    if cached is not None:
        return cached
    gen = env.scene.terrain.cfg.terrain_generator
    keys = list(gen.sub_terrains.keys())
    missing = [n for n in names if n not in keys]
    if missing:
        raise ValueError(f"exam_terrains {missing} not in terrain columns {keys}")
    env._xt_ep_exam_cols = torch.tensor([keys.index(n) for n in names], device=env.device)
    return env._xt_ep_exam_cols


def speed_from_tracking(env, env_ids, command_name: str, **kwargs) -> dict[str, float]:
    known = {f.name for f in fields(SpeedCurriculumParams)}
    unknown = set(kwargs) - known
    if unknown:
        raise TypeError(f"speed_from_tracking: unknown params {sorted(unknown)}")
    p = SpeedCurriculumParams(**kwargs)
    L = int(env.max_episode_length)
    B = int(p.interval_steps) or L
    counter = int(env.common_step_counter)
    _init_speed_state(env, p, B)
    if p.cap_override is not None and not getattr(env, "_xt_speed_override_done", False):
        # Once per task lineage: the flag is saved with the speed state, so a
        # later resume of THIS task keeps whatever the cap has become.
        new = min(max(float(p.cap_override), p.cap_min), p.cap_max)
        if new != float(env._xt_speed_cap):
            env._xt_speed_cap = new
            env._xt_speed_version = int(env._xt_speed_version) + 1
            env._xt_speed_changes = int(env._xt_speed_changes) + 1
        env._xt_speed_override_done = True
        env._xt_ep_ring = None  # fresh pool under the new version

    # Pool reset: first call, a restored version, or a counter jump (resume).
    last = getattr(env, "_xt_ep_last_counter", None)
    if (
        getattr(env, "_xt_ep_ring", None) is None
        or env._xt_ep_ring_version != int(env._xt_speed_version)
        or last is None
        or counter < last
        or counter - last > B
    ):
        _clear_pool(env, counter, B, valid_from=0 if last is None else counter)
    env._xt_ep_last_counter = counter

    # ---- pool the at-cap episodes that just ended (no host sync) ----
    if counter > 0 and getattr(env, "_xt_ep_version", None) is not None:
        ids = _all_ids(env, env_ids)
        rm = env.reward_manager
        weight = float(rm.get_term_cfg(p.reward_term).weight)
        scale = float(env.step_dt) if getattr(rm, "_scale_by_dt", True) else 1.0
        steps = env.episode_length_buf[ids].float()
        start = env._xt_ep_start_step[ids]
        sel = (
            env._xt_ep_at_cap[ids]
            & (env._xt_ep_version[ids] == int(env._xt_speed_version))
            & (start >= int(env._xt_ep_valid_from))
            & (steps > 0)
        )
        score = rm._episode_sums[p.reward_term][ids] / (weight * scale * steps.clamp(min=1.0))
        cols = _exam_columns(env, tuple(p.exam_terrains))
        if cols is not None:
            sel = sel & torch.isin(env._xt_ep_col[ids], cols)
        fell = env.reset_terminated[ids]
        selc = sel.float()
        metrics = env.command_manager.get_term(command_name).metrics
        if ATCAP_ERR_KEY in metrics:
            err_steps = metrics[ATCAP_STEPS_KEY][ids]
            has_err = sel & (err_steps > 0)
            err = metrics[ATCAP_ERR_KEY][ids] / err_steps.clamp(min=1.0)  # mean over the dash
        else:
            has_err = torch.zeros_like(sel)
            err = torch.zeros_like(score)
        he = has_err.float()
        if ATCAP_YAW_KEY in metrics:  # opt-in (track_atcap_yaw); same settled steps as err
            yaw = metrics[ATCAP_YAW_KEY][ids] / metrics[ATCAP_STEPS_KEY][ids].clamp(min=1.0)
            hy = he
        else:
            yaw = torch.zeros_like(score)
            hy = torch.zeros_like(score)
        rows = torch.stack(
            [selc, score * selc, (fell & sel).float(), err * he, he, yaw * hy, hy], dim=1
        )
        env._xt_ep_ring.index_add_(0, (start // B) % _RING, rows)

    # ---- decide only at fixed boundaries ----
    if counter >= int(env._xt_speed_next_check):
        nc = int(env._xt_speed_next_check)
        c = nc + ((counter - nc) // B) * B  # last boundary reached
        env._xt_speed_next_check = c + B
        j = int(env._xt_ep_fold_upto) + 1
        while (j + 1) * B + L <= c:  # every episode started in bucket j has ended
            env._xt_ep_acc += env._xt_ep_ring[j % _RING]
            env._xt_ep_ring[j % _RING] = 0.0
            j += 1
        env._xt_ep_fold_upto = j - 1
        n, s, f, e_sum, e_n, y_sum, y_n = env._xt_ep_acc.tolist()
        env._xt_ep_eligible = n
        env._xt_ep_pending = float(env._xt_ep_ring[:, 0].sum())
        if n >= p.min_episodes:
            track, fall_rate = s / n, f / n
            env._xt_speed_last_track = track
            env._xt_speed_last_fall_rate = fall_rate
            env._xt_speed_last_n = n
            abs_err = e_sum / e_n if e_n > 0 else float("nan")
            env._xt_speed_last_abs_err = abs_err
            # nan (no measured dash) never passes the absolute-error check.
            abs_ok = p.max_abs_err_up is None or abs_err < p.max_abs_err_up
            if p.max_hold_yaw_up is not None:
                # nan (no measured dash) never passes, as with the abs-error check.
                hold_yaw = y_sum / y_n if y_n > 0 else float("nan")
                env._xt_speed_last_hold_yaw = hold_yaw
                abs_ok = abs_ok and hold_yaw < p.max_hold_yaw_up
            cap = float(env._xt_speed_cap)
            # Opt-in extra lowering triggers (None = original rule: track only).
            # nan abs_err (no measured dash) never triggers a lowering.
            demote = track < p.demote_track
            if p.max_fall_rate_down is not None:
                demote = demote or fall_rate > p.max_fall_rate_down
            if p.max_abs_err_down is not None:
                demote = demote or abs_err > p.max_abs_err_down
            if track >= p.promote_track and fall_rate <= p.max_fall_rate and abs_ok:
                new = min(cap + p.cap_step, p.cap_max)
            elif demote:
                new = max(cap - p.cap_step, p.cap_min)
            else:
                new = cap
            new = round(new, 6)  # keep 0.1 steps exact (3.0 + 0.1 -> 3.1, not 3.1000000000000001)
            if new != cap:
                env._xt_speed_cap = new
                env._xt_speed_version = int(env._xt_speed_version) + 1
                env._xt_speed_changes = int(env._xt_speed_changes) + 1
                # Episodes starting from now carry the new version.
                _clear_pool(env, counter, B, valid_from=counter)
            else:
                # Held with enough evidence: start a fresh evidence window.
                env._xt_ep_acc.zero_()
                env._xt_ep_eligible = 0.0

    rate = _apply_cap(env, command_name, p)
    cap = float(env._xt_speed_cap)
    return {
        "cap": cap,
        "reverse": min(cap, p.reverse_max),
        "version": float(env._xt_speed_version),
        "changes": float(env._xt_speed_changes),
        "eligible_episodes": float(env._xt_ep_eligible),
        "pending_episodes": float(env._xt_ep_pending),
        "mature_through_bucket": float(env._xt_ep_fold_upto),
        "next_check_step": float(env._xt_speed_next_check),
        "last_track": float(env._xt_speed_last_track),
        "last_fall_rate": float(env._xt_speed_last_fall_rate),
        "last_decision_episodes": float(env._xt_speed_last_n),
        # -1 until a decision has measured an at-cap dash (keeps plots finite).
        "last_abs_err": (lambda v: -1.0 if v != v else v)(
            float(getattr(env, "_xt_speed_last_abs_err", float("nan")))),
        **({"last_hold_yaw": float(getattr(env, "_xt_speed_last_hold_yaw", float("nan")))}
           if p.max_hold_yaw_up is not None else {}),
        "track_std_max": p.track_std_ratio * cap,
        "max_progress_rate": rate,
    }


# ----------------------------------------------------------- terrain level --
def terrain_levels_progress(
    env,
    env_ids,
    command_name: str,
    promote_ratio: float = 0.8,
    demote_ratio: float = 0.4,
    min_cmd_dist: float = 1.0,
    per_column: bool = False,
) -> dict[str, torch.Tensor]:
    """Promote on progress along the command, not on straight-line distance.

    up:   no fall and ``progress >= promote_ratio * cmd_dist``
    down: (fell or ``progress < demote_ratio * cmd_dist``) and not up
    Envs with ``cmd_dist < min_cmd_dist`` (told to stand) do not move. Levels
    are frozen on the very first reset, as in mjlab's ``terrain_levels_vel``.

    ``per_column`` (opt-in) adds, per terrain column name: mean level of the
    envs in it, and among the episodes ending now the fall fraction and mean
    progress ratio (reported only on steps where one ended in that column).
    """
    terrain = env.scene.terrain
    assert terrain is not None
    term = env.command_manager.get_term(command_name)
    prog = term.metrics[PROGRESS_KEY][env_ids]
    cd = term.metrics[CMD_DIST_KEY][env_ids]
    valid = cd >= min_cmd_dist
    if int(env.common_step_counter) == 0:
        up = torch.zeros_like(valid)
        down = torch.zeros_like(valid)
    else:
        fell = env.reset_terminated[env_ids]
        up = valid & ~fell & (prog >= promote_ratio * cd)
        down = valid & ~up & (fell | (prog < demote_ratio * cd))
    terrain.update_env_origins(env_ids, up, down)

    levels = terrain.terrain_levels.float()
    vf = valid.float()
    ratio = (prog / cd.clamp(min=1e-6)) * vf
    out = {
        "mean": levels.mean(),
        "max": levels.max(),
        "progress_ratio": ratio.sum() / vf.sum().clamp(min=1.0),
        "promoted": up.float().sum(),
        "demoted": down.float().sum(),
    }
    if per_column and getattr(terrain, "terrain_types", None) is not None:
        names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
        col_all = terrain.terrain_types
        col_now = col_all[env_ids]
        fell_now = (env.reset_terminated[env_ids].float() if int(env.common_step_counter) > 0
                    else torch.zeros_like(vf))
        for c, name in enumerate(names):
            in_col = (col_all == c).float()
            out[f"level/{name}"] = (levels * in_col).sum() / in_col.sum().clamp(min=1.0)
            # Only when an episode ended in this column now: the logger averages
            # whatever is reported, so a placeholder would bias the mean.
            m = (col_now == c).float()
            if float(m.sum()) > 0:
                out[f"fall/{name}"] = (fell_now * m).sum() / m.sum()
            mv = m * vf
            if float(mv.sum()) > 0:
                out[f"progress/{name}"] = (ratio * mv).sum() / mv.sum()
    return out
