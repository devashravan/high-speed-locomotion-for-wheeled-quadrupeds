"""Where each axle is relative to its hip, per PHYSICS substep (Codex rounds 43-45).

``AxleHipSensor`` keeps, for every listed (site, body) pair, the horizontal distance of the site ahead of the body
along the trunk's heading for the last ``history_length`` physics substeps: ``data`` is ``[N, W, H]``, newest
first, the same layout as the wheel contact sensor's ``force_history``. ``Scene.update`` calls both sensors right
after each physics substep, and both read the same forward pass (positions and contact forces of the state
before that substep's integration), so sample ``k`` of one belongs to sample ``k`` of the other. With
``history_length`` equal to the env's decimation the buffer holds exactly one control step when the rewards are
computed, also on the first step after a reset.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import mujoco_warp as mjwarp
import torch
from mjlab.entity import Entity
from mjlab.sensor.sensor import Sensor, SensorCfg


@dataclass
class AxleHipSensorCfg(SensorCfg):
    entity: str = "robot"
    site_names: tuple[str, ...] = ()
    """Axle sites, in the order of the wheel contact sensor's primaries."""
    body_names: tuple[str, ...] = ()
    """The body whose origin is each wheel's hip pitch axis (the thigh link), same order."""
    history_length: int = 4

    def build(self) -> AxleHipSensor:
        return AxleHipSensor(self)


class AxleHipSensor(Sensor[torch.Tensor]):
    def __init__(self, cfg: AxleHipSensorCfg) -> None:
        super().__init__()
        self.cfg = cfg
        if len(cfg.site_names) != len(cfg.body_names) or not cfg.site_names:
            raise ValueError(f"Sensor '{cfg.name}': site_names and body_names must pair up")
        self._entity: Entity | None = None
        self._hist: torch.Tensor | None = None

    def edit_spec(self, scene_spec: mujoco.MjSpec, entities: dict[str, Entity]) -> None:
        del scene_spec                                   # nothing to add to the model
        self._entity = entities[self.cfg.entity]

    def initialize(self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str) -> None:
        del mj_model, model
        ent = self._entity
        assert ent is not None
        s_loc, _ = ent.find_sites(self.cfg.site_names, preserve_order=True)
        b_loc, _ = ent.find_bodies(self.cfg.body_names, preserve_order=True)
        self._site_ids = ent.indexing.site_ids[torch.as_tensor(s_loc, device=device, dtype=torch.long)]
        self._body_ids = ent.indexing.body_ids[torch.as_tensor(b_loc, device=device, dtype=torch.long)]
        self._root_id = int(ent.indexing.root_body_id)
        self._data = data
        self._hist = torch.zeros(data.time.shape[0], len(s_loc), self.cfg.history_length, device=device)

    def _now(self) -> torch.Tensor:
        """[N, W] each site ahead of its body along the trunk's horizontal heading [m]."""
        d = self._data
        q = d.xquat[:, self._root_id]                                    # (w, x, y, z)
        fx = 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2)                   # the trunk's x axis in the world,
        fy = 2.0 * (q[:, 1] * q[:, 2] + q[:, 0] * q[:, 3])               # projected on the ground
        f = torch.stack((fx, fy), dim=-1)
        f = f / torch.linalg.norm(f, dim=-1, keepdim=True).clamp_min(1e-6)
        rel = d.site_xpos[:, self._site_ids, :2] - d.xpos[:, self._body_ids, :2]
        return (rel * f.unsqueeze(1)).sum(dim=-1)

    def update(self, dt: float) -> None:
        super().update(dt)
        assert self._hist is not None
        self._hist = torch.roll(self._hist, shifts=1, dims=-1)
        self._hist[..., 0] = self._now()
        self._invalidate_cache()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)                           # the next control step overwrites every sample

    def _compute_data(self) -> torch.Tensor:
        assert self._hist is not None
        return self._hist
