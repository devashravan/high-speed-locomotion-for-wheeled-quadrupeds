"""Phase13: speed on the competition's terrain, continued from ``p8_4400_mirror``. See ``docs/phase13.md``.

New reward terms (everything else is the Phase10-12 stack):

* ``stance_stroke13``: SIGNED stroke of the grounded wheels, v_base_x - v_axle_x. A grounded
  wheel swept back under the body (the leg pushing) pays, one dragged forward costs. Above the
  ~3.4 m/s rolling limit this is where speed comes from (team ``speed-run`` §2: stroke trot).
* ``no_wheel_down13``: 1 while no wheel touches the ground under a moving command
  (team hardware rule: no flight phases).
* ``leg_speed_reserve13``: leg joint speed above ``u0`` of its no-load speed (motor threshold).

Wheel contact as the official evaluator: ``EVAL_WHEEL_COLLISION`` (condim 6, friction 0.8 /
0.02 / 0.01, solimp width 0.001), with the rolling coefficient randomized per robot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .phase10 import _axle_vx_b, _gate, _wheel_force

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def stance_stroke13(env: "ManagerBasedRlEnv", sensor_name: str, site_cfg: SceneEntityCfg,
                    command_name: str, v0: float = 3.0, v1: float = 3.5, max_back: float = 5.0,
                    max_fwd: float = 1.0, contact_force: float = 10.0) -> torch.Tensor:
    """Mean over grounded wheels of clamp(v_base_x - v_axle_x, -max_fwd, max_back), gated by the command."""
    grounded = (_wheel_force(env, sensor_name) > contact_force).float()
    v_base = env.scene[site_cfg.name].data.root_link_lin_vel_b[:, 0:1]
    stroke = (v_base - _axle_vx_b(env, site_cfg)).clamp(-max_fwd, max_back) * grounded
    return _gate(env, command_name, v0, v1) * stroke.sum(dim=1) / grounded.sum(dim=1).clamp(min=1.0)


def no_wheel_down13(env: "ManagerBasedRlEnv", sensor_name: str, command_name: str = "twist",
                    cmd_min: float = 0.5, contact_force: float = 1.0) -> torch.Tensor:
    """1 while no wheel carries load and the planar command is at least ``cmd_min`` m/s."""
    airborne = (_wheel_force(env, sensor_name) <= contact_force).all(dim=1)
    moving = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) >= cmd_min
    return (airborne & moving).float()


def leg_speed_reserve13(env: "ManagerBasedRlEnv", u0: float = 0.85, max_excess: float = 0.5,
                        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Leg joint speed above ``u0`` x its own no-load speed, squared, summed (0 below the threshold)."""
    from .rewards import joint_velocity_reserve

    return joint_velocity_reserve(env, u0=u0, asset_cfg=asset_cfg, max_excess=max_excess)
