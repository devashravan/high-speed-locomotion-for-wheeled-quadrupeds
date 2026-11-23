"""DC motor actuator with a measured (quadratic) torque-speed curve.

mjlab's ``DcMotorActuator`` uses a straight line from stall torque to the
no-load speed. This one uses a curve fitted to measured data instead. Per
joint, JOINT-side (so a geared joint carries its reduction in the coefficients):

    drive(w) = clamp(c0 - c1 |w| - c2 w^2, 0, effort_limit)
    w >= 0:  tau in [-effort_limit, drive(w)]
    w <  0:  tau in [-drive(w),     effort_limit]

Motoring (torque along the motion) follows the curve. Braking (torque against
the motion) gets the full ``effort_limit`` at any speed, as in mjlab's law; there
is no braking-side data yet. Past the zero-torque speed the motor can't drive
at all (the curve is held at 0, not extrapolated below it).

``saturation_effort`` and ``velocity_limit`` are kept from the parent config so
code that reads them still works: set them to the plateau torque and the
zero-torque speed of the curve (``__post_init__`` checks the second).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.pd_actuator import IdealPdActuator, pd_torque

if TYPE_CHECKING:
    from mjlab.entity import Entity


def quadratic_zero_speed(c0: float, c1: float, c2: float) -> float:
    """Speed where c0 - c1 w - c2 w^2 reaches 0 (positive root)."""
    if c2 == 0.0:
        return c0 / c1
    return (-c1 + math.sqrt(c1 * c1 + 4.0 * c2 * c0)) / (2.0 * c2)


def quadratic_dc_motor_clip(
    effort: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    force_limit: torch.Tensor,
    vel: torch.Tensor,
) -> torch.Tensor:
    """Clip effort to the measured torque-speed curve (see module docstring)."""
    s = vel.abs()
    drive = torch.minimum((c0 - c1 * s - c2 * s * s).clamp(min=0.0), force_limit)
    forward = vel >= 0.0
    max_effort = torch.where(forward, drive, force_limit)
    min_effort = torch.where(forward, -force_limit, -drive)
    return torch.clamp(effort, min=min_effort, max=max_effort)


@dataclass(kw_only=True)
class QuadraticDcMotorActuatorCfg(DcMotorActuatorCfg):
    """``DcMotorActuatorCfg`` with a measured quadratic motoring curve."""

    torque_speed_coeffs: tuple[float, float, float]
    """(c0, c1, c2), JOINT-side: drive torque = c0 - c1 |w| - c2 w^2 [N m, rad/s]."""

    def __post_init__(self) -> None:
        super().__post_init__()
        w0 = quadratic_zero_speed(*self.torque_speed_coeffs)
        if not math.isclose(self.velocity_limit, w0, rel_tol=1e-3):
            raise ValueError(
                f"velocity_limit {self.velocity_limit} must be the curve's "
                f"zero-torque speed {w0:.4f} rad/s"
            )

    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> QuadraticDcMotorActuator:
        return QuadraticDcMotorActuator(self, entity, target_ids, target_names)


class QuadraticDcMotorActuator(DcMotorActuator[QuadraticDcMotorActuatorCfg]):
    """DC motor whose motoring torque follows a measured quadratic curve."""

    param_names = (
        *IdealPdActuator.param_names,
        "tvs_c0",
        "tvs_c1",
        "tvs_c2",
    )

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        return quadratic_dc_motor_clip(
            torque,
            params["tvs_c0"],
            params["tvs_c1"],
            params["tvs_c2"],
            params["force_limit"],
            cmd.vel,
        )

    def initialize(
        self,
        mj_model: mujoco.MjModel,
        model: mjwarp.Model,
        data: mjwarp.Data,
        device: str,
    ) -> None:
        super().initialize(mj_model, model, data, device)
        shape = (data.nworld, len(self._target_names))
        c0, c1, c2 = self.cfg.torque_speed_coeffs
        self.tvs_c0 = torch.full(shape, c0, dtype=torch.float, device=device)
        self.tvs_c1 = torch.full(shape, c1, dtype=torch.float, device=device)
        self.tvs_c2 = torch.full(shape, c2, dtype=torch.float, device=device)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        assert self.force_limit is not None
        assert self._joint_vel_clipped is not None
        return quadratic_dc_motor_clip(
            effort, self.tvs_c0, self.tvs_c1, self.tvs_c2,
            self.force_limit, self._joint_vel_clipped,
        )
