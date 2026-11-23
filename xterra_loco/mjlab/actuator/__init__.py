"""xTerra actuator models for mjlab (mirrors mjlab/actuator/)."""

from .quadratic_dc_actuator import (  # noqa: F401
    QuadraticDcMotorActuator,
    QuadraticDcMotorActuatorCfg,
    quadratic_dc_motor_clip,
    quadratic_zero_speed,
)
