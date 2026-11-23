"""DC motor actuator on a measured torque-speed curve (mirrors
``mjlab/actuator/dc_actuator.py``).

mjlab's :class:`DcMotorActuator` limits the PD torque to a straight line from the
stall torque at rest to zero at ``velocity_limit``. xTerra's dyno curve for the
leg motors (``dhav1w_constants.MEASURED_LEG_*``) is a plateau to a corner speed,
then a quadratic fall, 2-5x stronger than that line above ~10 rad/s at the joint:

    tau_m(w) = min(plateau, c0 - c1 w - c2 w^2), clipped at 0      (motor side)
    tau_j(w_j) = ratio * tau_m(ratio * w_j)                        (joint side)

with ``ratio`` 1 for hip / thigh and 2 for the knee (torque x2 at half the
speed).

* **Motoring** (torque along the joint's motion) is limited by the curve at
  ``|w_j|``, the same both ways (xTerra's plot mirrors it to negative speed).
* **Braking** (torque against the motion) has no data yet. Its limit is
  ``brake_mix * curve + (1 - brake_mix) * force_limit``: 1 = the motoring curve
  mirrored (weak at speed), 0 = the full continuous torque (what mjlab's DC model
  gives when braking).
* Per env and joint, ``torque_scale`` scales the torque and ``speed_scale`` the
  speed axis (unit scatter, battery sag); :func:`...domain_randomization.measured_motor_scatter`
  draws them and ``brake_mix`` at reset.

The config keeps every :class:`DcMotorActuatorCfg` field (``saturation_effort``,
``velocity_limit``, ``effort_limit``), so ``deploy.yaml`` reports the same
values as before. ``no_load_speed`` is the joint-side zero-torque speed of the
measured curve, read by the no-load-speed penalty.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.pd_actuator import pd_torque

if TYPE_CHECKING:
    from mjlab.entity import Entity


def measured_torque_limit(
    speed: torch.Tensor,
    plateau: float,
    c0: float,
    c1: float,
    c2: float,
    ratio: torch.Tensor | float,
    torque_scale: torch.Tensor | float = 1.0,
    speed_scale: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """Joint-side motoring torque available at joint speed ``|speed|``."""
    w = ratio * speed.abs() / speed_scale
    tau = torch.clamp(torch.minimum(torch.full_like(w, plateau), c0 - c1 * w - c2 * w * w), min=0.0)
    return ratio * torque_scale * tau


@dataclass(kw_only=True)
class MeasuredDcMotorActuatorCfg(DcMotorActuatorCfg):
    """:class:`DcMotorActuatorCfg` with the torque limit on a measured curve."""

    curve_plateau: float
    curve_c0: float
    curve_c1: float
    curve_c2: float
    curve_ratio: float = 1.0
    """Motor turns per joint turn (and torque multiplier): 1 hip / thigh, 2 knee."""
    no_load_speed: float
    """Joint-side zero-torque speed of the measured curve [rad/s]."""
    brake_mix: float = 1.0
    """Default braking limit before the scatter event runs (1 = mirrored curve)."""

    def build(self, entity: Entity, target_ids: list[int], target_names: list[str]) -> MeasuredDcMotorActuator:
        return MeasuredDcMotorActuator(self, entity, target_ids, target_names)


class MeasuredDcMotorActuator(DcMotorActuator[MeasuredDcMotorActuatorCfg]):
    """PD torque clipped to the measured torque-speed curve (see module doc)."""

    param_names = (
        *DcMotorActuator.param_names,
        "curve_ratio",
        "torque_scale",
        "speed_scale",
        "brake_mix",
    )
    # Fused groups call the static control_law with the parameter tensors only,
    # so the curve's shape (one curve for every measured leg motor) is class data.
    _curve: tuple[float, float, float, float] | None = None

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        curve = MeasuredDcMotorActuator._curve
        assert curve is not None, "MeasuredDcMotorActuator used before initialize()"
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        vel = cmd.vel
        motor = measured_torque_limit(vel, *curve, params["curve_ratio"], params["torque_scale"], params["speed_scale"])
        force_limit = params["force_limit"]
        brake = params["brake_mix"] * motor + (1.0 - params["brake_mix"]) * force_limit
        upper = torch.where(vel >= 0.0, motor, brake)  # positive torque: motoring if moving forward
        lower = -torch.where(vel <= 0.0, motor, brake)
        upper = torch.minimum(upper, force_limit)
        lower = torch.maximum(lower, -force_limit)
        return torch.clamp(torque, min=lower, max=upper)

    def __init__(self, cfg: MeasuredDcMotorActuatorCfg, entity: Entity, target_ids: list[int],
                 target_names: list[str]) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        curve = (cfg.curve_plateau, cfg.curve_c0, cfg.curve_c1, cfg.curve_c2)
        if MeasuredDcMotorActuator._curve is not None and MeasuredDcMotorActuator._curve != curve:
            raise ValueError(f"one measured curve per process: {MeasuredDcMotorActuator._curve} vs {curve}")
        MeasuredDcMotorActuator._curve = curve
        self.curve_ratio: torch.Tensor | None = None
        self.torque_scale: torch.Tensor | None = None
        self.speed_scale: torch.Tensor | None = None
        self.brake_mix: torch.Tensor | None = None

    def initialize(self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        shape = (data.nworld, len(self._target_names))
        self.curve_ratio = torch.full(shape, float(self.cfg.curve_ratio), device=device)
        self.torque_scale = torch.ones(shape, device=device)
        self.speed_scale = torch.ones(shape, device=device)
        self.brake_mix = torch.full(shape, float(self.cfg.brake_mix), device=device)
