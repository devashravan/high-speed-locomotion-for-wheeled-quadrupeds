"""Phase6 reward terms. Builds on :mod:`.rewards` and :mod:`.phase5_rewards`
without changing them.

* :func:`speed_relaxed` -- ``phase5_rewards.speed_gated`` for penalties whose
  params name joints or bodies (it resolves the nested entity cfgs).
* :func:`speed_scaled`  -- the opposite: a penalty that GROWS with the forward
  command (stability guards at speed).
* :func:`beyond_roll_speed_linear` -- metres per second actually gained above
  the wheels' rolling limit, capped at the command (no overshoot pay).
* :func:`adaptive_gait` -- clock-free leg-coordination bonus at high commands.
  It pays the BEST of a bound (front pair together, rear pair together, front
  and rear alternating) and a trot (diagonals together), so the policy picks
  whichever pattern lets the legs push; below the gate it pays nothing and the
  robot just rolls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .phase5_rewards import fast_gate

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.sensor import ContactSensor


def _resolved(env: "ManagerBasedRlEnv", params: dict) -> dict:
    """Resolve ``SceneEntityCfg`` values of a WRAPPED term's params, once.

    mjlab's reward manager resolves entity cfgs (joint names -> ids) only in a
    term's top-level params; a wrapped term's own params sit one level down.
    """
    for v in params.values():
        if isinstance(v, SceneEntityCfg) and not getattr(v, "_xt_resolved", False):
            v.resolve(env.scene)
            v._xt_resolved = True
    return params


def speed_relaxed(
    env: "ManagerBasedRlEnv",
    inner: Callable[..., torch.Tensor],
    inner_params: dict,
    command_name: str = "twist",
    v_on: float = 3.0,
    v_full: float = 3.6,
    relax: float = 0.6,
) -> torch.Tensor:
    """``inner * (1 - relax * fast_gate)``: Phase5's ``speed_gated``, plus
    entity-cfg resolution, for penalties whose params name joints or bodies."""
    val = inner(env, **_resolved(env, inner_params))
    return val * (1.0 - relax * fast_gate(env, command_name, v_on, v_full))


def speed_scaled(
    env: "ManagerBasedRlEnv",
    inner: Callable[..., torch.Tensor],
    inner_params: dict,
    command_name: str = "twist",
    v_on: float = 3.0,
    v_full: float = 6.0,
    gain: float = 1.0,
) -> torch.Tensor:
    """``inner(env, **inner_params) * (1 + gain * fast_gate)``: unchanged at or
    below ``v_on`` forward command, ``1 + gain`` times as strong at ``v_full``."""
    val = inner(env, **_resolved(env, inner_params))
    return val * (1.0 + gain * fast_gate(env, command_name, v_on, v_full))


def beyond_roll_speed_linear(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    v_roll: float = 3.2,
    ramp: float = 0.4,
) -> torch.Tensor:
    """``clamp(v_x - v_roll, 0, cmd_x - v_roll)`` [m/s], faded in over
    ``v_roll .. v_roll + ramp`` of command.

    Phase5's version paid the SHARE of the excess reached (bounded by 1), so
    1 m/s short at a 6 m/s command still earned 64 %. This pays every m/s,
    so each extra m/s is worth the same and running short costs.
    """
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    v_x = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    gain = torch.minimum(v_x - v_roll, cmd_x - v_roll).clamp(min=0.0)
    return gain * fast_gate(env, command_name, v_roll, v_roll + ramp)


def adaptive_gait(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    v_on: float = 3.4,
    v_full: float = 4.4,
    std: float = 0.1,
    max_err: float = 0.2,
) -> torch.Tensor:
    """max(bound, trot) coordination kernel, gated on the forward command.

    Same air/contact-time kernel as ``rewards.lateral_trot_sync`` and
    ``go2_parity_rewards.GaitReward``: no clock, no frequency, no phase
    targets, so stride length and timing stay the policy's choice. Wheel
    order in the contact sensor: FL, FR, RL, RR. Pure rolling (all wheels in
    contact) scores about 0.2 of a clean bound, so the bonus pays for actually
    alternating the legs.
    """
    contact: "ContactSensor" = env.scene[sensor_name]
    air = contact.data.current_air_time
    con = contact.data.current_contact_time
    assert air is not None and con is not None
    m2 = max_err ** 2

    def _sync(a, b):
        e = (torch.clip(torch.square(air[:, a] - air[:, b]), max=m2)
             + torch.clip(torch.square(con[:, a] - con[:, b]), max=m2))
        return torch.exp(-e / std)

    def _async(a, b):
        e = (torch.clip(torch.square(air[:, a] - con[:, b]), max=m2)
             + torch.clip(torch.square(con[:, a] - air[:, b]), max=m2))
        return torch.exp(-e / std)

    bound = _sync(0, 1) * _sync(2, 3) * _async(0, 2) * _async(1, 3)
    trot = _sync(0, 3) * _sync(1, 2) * _async(0, 1) * _async(2, 3)
    return torch.maximum(bound, trot) * fast_gate(env, command_name, v_on, v_full)
