"""Remember even one forbidden contact between policy decisions."""

from dataclasses import dataclass

import torch
from mjlab.sensor.contact_sensor import ContactSensor, ContactSensorCfg


@dataclass
class EpisodeContactSensorCfg(ContactSensorCfg):
    def build(self):
        return EpisodeContactSensor(self)


class EpisodeContactSensor(ContactSensor):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.touched = torch.zeros(data.time.shape[0], dtype=torch.bool, device=device)

    def update(self, dt):
        super().update(dt)
        self.touched.logical_or_(self.data.found.any(dim=1))

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.touched[slice(None) if env_ids is None else env_ids] = False
