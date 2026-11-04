"""Yaw-range curriculum gated on each turning behaviour separately (V2-Yaw).

``yaw_from_tracking(env, env_ids, command_name, **params)`` follows mjlab's
``CurriculumTermCfg`` signature and, like the speed curriculum, runs before the
command term resets, so it reads each finished episode's yaw sums (the command
term's ``track_yaw_stats`` metrics, see ``mdp/commands.py``).

The fleet-wide yaw cap (``ranges.ang_vel_z = (-cap, cap)``) is RAISED by
``cap_step`` at a fixed step boundary only when, over that window,
* left turns at speed AND right turns at speed each pass (relative error
  sum|err| / sum|cmd| <= ``max_rel_err``; one direction cannot hide the other),
* turning in place passes the same bar, and
* heading-hold does not regress (mean |yaw rate| while commanded straight
  <= ``max_hold_abs``),
each with at least ``min_steps`` measured steps. It is never lowered below
``cap_init`` (the range the policy was already trained on).

``_xt_yaw_*`` attributes are saved and restored by the runner on ``--resume``;
the per-window accumulator is ``_xt_ep_yaw_acc`` (transient, never restored).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

_KEYS = (
    "yaw_hold_abs", "yaw_hold_sgn", "yaw_hold_cnt",
    "yaw_l_err", "yaw_l_mag", "yaw_l_cnt",
    "yaw_r_err", "yaw_r_mag", "yaw_r_cnt",
    "yaw_p_err", "yaw_p_mag", "yaw_p_cnt",
)


@dataclass
class YawCurriculumParams:
    cap_init: float = 1.0
    cap_max: float = 2.0
    cap_step: float = 0.25
    max_rel_err: float = 0.25
    max_hold_abs: float = 0.05
    min_steps: int = 2000
    interval_steps: int = 0  # 0 -> env.max_episode_length


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def yaw_from_tracking(env, env_ids, command_name: str, **kwargs) -> dict[str, float]:
    known = {f.name for f in fields(YawCurriculumParams)}
    unknown = set(kwargs) - known
    if unknown:
        raise TypeError(f"yaw_from_tracking: unknown params {sorted(unknown)}")
    p = YawCurriculumParams(**kwargs)
    B = int(p.interval_steps) or int(env.max_episode_length)
    counter = int(env.common_step_counter)
    term = env.command_manager.get_term(command_name)
    metrics = term.metrics
    missing = [k for k in _KEYS if k not in metrics]
    if missing:
        raise ValueError(f"yaw_from_tracking needs the command term's track_yaw_stats ({missing[0]})")

    if getattr(env, "_xt_yaw_cap", None) is None:
        env._xt_yaw_cap = float(p.cap_init)
        env._xt_yaw_changes = 0
        env._xt_yaw_next_check = counter + B
        env._xt_yaw_last = {}
    if getattr(env, "_xt_ep_yaw_acc", None) is None:
        env._xt_ep_yaw_acc = torch.zeros(len(_KEYS), device=env.device)
    if counter < int(env._xt_yaw_next_check) - B:  # counter jumped back (fresh process)
        env._xt_yaw_next_check = counter + B

    ids = env_ids if env_ids is not None else torch.arange(env.num_envs, device=env.device)
    if counter > 0 and len(ids) > 0:
        env._xt_ep_yaw_acc += torch.stack([metrics[k][ids].sum() for k in _KEYS])

    if counter >= int(env._xt_yaw_next_check):
        env._xt_yaw_next_check = counter + B
        a = dict(zip(_KEYS, env._xt_ep_yaw_acc.tolist()))
        last = {
            "left_rel_err": _ratio(a["yaw_l_err"], a["yaw_l_mag"]),
            "right_rel_err": _ratio(a["yaw_r_err"], a["yaw_r_mag"]),
            "place_rel_err": _ratio(a["yaw_p_err"], a["yaw_p_mag"]),
            "hold_abs": _ratio(a["yaw_hold_abs"], a["yaw_hold_cnt"]),
            "hold_bias": _ratio(a["yaw_hold_sgn"], a["yaw_hold_cnt"]),
            "left_steps": a["yaw_l_cnt"],
            "right_steps": a["yaw_r_cnt"],
            "place_steps": a["yaw_p_cnt"],
            "hold_steps": a["yaw_hold_cnt"],
        }
        enough = min(a["yaw_l_cnt"], a["yaw_r_cnt"], a["yaw_p_cnt"], a["yaw_hold_cnt"]) >= p.min_steps
        if enough:
            # nan comparisons are False, so a missing measurement never passes.
            ok = (
                last["left_rel_err"] <= p.max_rel_err
                and last["right_rel_err"] <= p.max_rel_err
                and last["place_rel_err"] <= p.max_rel_err
                and last["hold_abs"] <= p.max_hold_abs
            )
            if ok and env._xt_yaw_cap < p.cap_max:
                env._xt_yaw_cap = min(float(env._xt_yaw_cap) + p.cap_step, p.cap_max)
                env._xt_yaw_changes = int(env._xt_yaw_changes) + 1
            env._xt_ep_yaw_acc.zero_()
        env._xt_yaw_last = last

    cap = float(env._xt_yaw_cap)
    term.cfg.ranges.ang_vel_z = (-cap, cap)
    out = {"cap": cap, "changes": float(env._xt_yaw_changes)}
    out.update({k: float(v) for k, v in (env._xt_yaw_last or {}).items()})
    return out
