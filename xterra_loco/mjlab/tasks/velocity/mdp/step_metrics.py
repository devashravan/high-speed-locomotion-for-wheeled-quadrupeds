"""Per-step metrics that tell stepping from hopping (mjlab ``MetricsTermCfg`` funcs).

Logged under ``Episode_Metrics/`` as per-episode means (or maxima). Healthy
stepping lifts SOME wheels; a hop lifts the base and ALL four wheels at once.

* ``base_vz_abs``       |vertical base velocity| [m/s]            (bouncing)
* ``base_clearance``    base height above the terrain [m]; use reduce="max"
                        for the per-episode peak
* ``base_high``         1 while the base is > ``margin`` above its nominal
                        clearance (a hop raises the trunk, a step does not)
* ``airborne_wheels``   number of wheels out of contact (0..4)    (leg use)
* ``flight``            1 while ALL wheels are airborne           (a jump)
* ``long_air``          fraction of wheels airborne > ``min_air_s``
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def base_vz_abs(env: "ManagerBasedRlEnv") -> torch.Tensor:
    return env.scene["robot"].data.root_link_lin_vel_w[:, 2].abs()


def base_clearance(env: "ManagerBasedRlEnv", sensor_name: str = "base_height_scan") -> torch.Tensor:
    return env.scene[sensor_name].data.heights.mean(dim=1)


def base_high(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "base_height_scan",
    nominal: float = 0.44049,
    margin: float = 0.08,
) -> torch.Tensor:
    return (env.scene[sensor_name].data.heights.mean(dim=1) > nominal + margin).float()


def _airborne(env, sensor_name: str) -> torch.Tensor:
    found = env.scene[sensor_name].data.found  # [B, N] contacts per wheel slot
    return found <= 0


def airborne_wheels(env: "ManagerBasedRlEnv", sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    return _airborne(env, sensor_name).float().sum(dim=1)


def flight(env: "ManagerBasedRlEnv", sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    return _airborne(env, sensor_name).all(dim=1).float()


def long_air(
    env: "ManagerBasedRlEnv", sensor_name: str = "wheels_ground_contact", min_air_s: float = 0.3
) -> torch.Tensor:
    air = env.scene[sensor_name].data.current_air_time  # [B, N] seconds
    return (air > min_air_s).float().mean(dim=1)


def two_plus_airborne(env: "ManagerBasedRlEnv", sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """1 while two or more wheels are off the ground at the same time."""
    return (_airborne(env, sensor_name).sum(dim=1) >= 2).float()
