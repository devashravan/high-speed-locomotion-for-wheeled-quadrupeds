"""Phase5 reward terms: forward speed above the wheels' rolling limit.

The wheels stop driving at 40 rad/s x 0.086 m = 3.44 m/s; past it the legs must
push. These terms only add to :mod:`.rewards` (nothing there is changed).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def fast_gate(env: "ManagerBasedRlEnv", command_name: str, v_on: float, v_full: float) -> torch.Tensor:
    """0 at forward commands <= ``v_on``, 1 at >= ``v_full``, linear between."""
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    return torch.clamp((cmd_x - v_on) / max(v_full - v_on, 1e-6), 0.0, 1.0)


def speed_gated(
    env: "ManagerBasedRlEnv",
    inner: Callable[..., torch.Tensor],
    inner_params: dict,
    command_name: str = "twist",
    v_on: float = 3.0,
    v_full: float = 3.4,
    relax: float = 1.0,
) -> torch.Tensor:
    """``inner(env, **inner_params)`` scaled by ``1 - relax * fast_gate(cmd_x)``.

    Turns a gait-shaping penalty off for fast forward commands only: past the
    rolling limit the legs lift, swing, touch down and push asymmetrically, which
    ``wheel_air_dwell``, ``wheel_contact_cycles`` and ``stance_symmetry`` charge.
    Below ``v_on`` the inner term is unchanged. ``inner`` must be a plain
    function (the reward manager only instantiates class terms at top level).
    """
    val = inner(env, **inner_params)
    return val * (1.0 - relax * fast_gate(env, command_name, v_on, v_full))


def beyond_roll_speed(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    v_roll: float = 3.2,
    ramp: float = 0.4,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Share of the commanded speed above ``v_roll`` that is actually reached.

    ``clamp((v_x - v_roll) / (cmd_x - v_roll), 0, 1)``, faded in over ``ramp``
    m/s of forward command past ``v_roll``. Linear, so every extra 0.1 m/s the
    legs add is paid even where the exp tracking kernel is flat; overshoot is
    not paid.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    v_x = asset.data.root_link_lin_vel_b[:, 0]
    excess = torch.clamp((v_x - v_roll) / (cmd_x - v_roll).clamp(min=0.1), 0.0, 1.0)
    return excess * fast_gate(env, command_name, v_roll, v_roll + ramp)
