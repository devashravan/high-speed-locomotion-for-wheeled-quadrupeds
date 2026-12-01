"""Episode contact terminations for existing scene sensors."""

from __future__ import annotations

from dataclasses import fields

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.sensor import ContactSensorCfg

from xterra_loco.mjlab.sensor.episode_contact import EpisodeContactSensor, EpisodeContactSensorCfg


def latched_any_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    sensor = env.scene[sensor_name]
    assert isinstance(sensor, EpisodeContactSensor)
    return sensor.touched


def apply_contact_latch(cfg: ManagerBasedRlEnvCfg, sensor_names: tuple[str, ...]) -> None:
    """Latch the named contact sensors with their existing matches and data fields."""
    sensors = {sensor.name: sensor for sensor in cfg.scene.sensors or ()}
    for name in sensor_names:
        sensor = sensors[name]
        if not isinstance(sensor, ContactSensorCfg):
            raise TypeError(f"Sensor '{name}' must be a ContactSensorCfg")
        options = {field.name: getattr(sensor, field.name) for field in fields(ContactSensorCfg)}
        if "found" not in options["fields"]:
            options["fields"] = (*options["fields"], "found")
        sensors[name] = EpisodeContactSensorCfg(**options)

    cfg.scene.sensors = tuple(sensors.values())
    for name in sensor_names:
        cfg.terminations[name] = TerminationTermCfg(
            func=latched_any_contact, params={"sensor_name": name}
        )


def apply_ground_contact_latch(cfg: ManagerBasedRlEnvCfg) -> None:
    """Also latch DHAV-1W leg and trunk terrain matches, excluding wheels."""
    apply_contact_latch(cfg, ("leg_terrain_contact", "trunk_ground_touch"))
    cfg.terminations["base_contact"] = cfg.terminations.pop("trunk_ground_touch")
