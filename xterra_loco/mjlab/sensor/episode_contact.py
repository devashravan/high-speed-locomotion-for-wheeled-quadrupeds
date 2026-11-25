"""Latch a matched contact until its environment resets."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import mujoco_warp as mjwarp
import torch
from mjlab.sensor.contact_sensor import ContactSensor, ContactSensorCfg


@dataclass
class EpisodeContactSensorCfg(ContactSensorCfg):
    def build(self) -> EpisodeContactSensor:
        return EpisodeContactSensor(self)


class EpisodeContactSensor(ContactSensor):
    """Keep one contact flag per environment, independent of contact force."""

    def __init__(self, cfg: EpisodeContactSensorCfg) -> None:
        super().__init__(cfg)
        if "found" not in cfg.fields:
            raise ValueError(f"Sensor '{cfg.name}' requires the 'found' field")

    def initialize(
        self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str
    ) -> None:
        super().initialize(mj_model, model, data, device)
        self.touched = torch.zeros(data.time.shape[0], dtype=torch.bool, device=device)

    def update(self, dt: float) -> None:
        super().update(dt)
        # Scene.update calls this immediately after each physics substep.
        found = self._extract_sensor_data().found
        assert found is not None
        self.touched.logical_or_((found > 0).any(dim=1))

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        self.touched[slice(None) if env_ids is None else env_ids] = False
