"""Training rewards for measured wheel–leg coordination and self-clearance."""

import json
from pathlib import Path

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import quat_apply_inverse

from .rewards import _wheel_contact_force_mag

STRIDE_PATH = Path(__file__).resolve().parents[1] / "config/dhav1w/held_stride.json"


class held_stride(ManagerTermBase):
    """Match a short rolling window against every phase of the measured stride."""

    def __init__(self, cfg, env):
        super().__init__(env)
        reference = json.loads(STRIDE_PATH.read_text(encoding="utf-8"))
        self.contact_n = reference["contact_n"]
        self.speed = reference["steady_speed_mps"]
        template = torch.tensor(reference["template"], device=env.device)
        phases = torch.arange(len(template), device=env.device)
        offsets = torch.arange(-3, 1, device=env.device)
        self.windows = template[(phases[:, None] + offsets) % len(template)]
        self.history = torch.zeros((env.num_envs, len(offsets), 2, 4), device=env.device)
        self.count = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.base_id = env.sim.mj_model.body("robot/base").id

    def reset(self, env_ids=None):
        self.count[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env, command_name, sensor_name, site_cfg, decay_steps):
        fade = max(0.0, 1.0 - env.common_step_counter / decay_steps)
        if fade == 0.0:
            return torch.zeros_like(self.count, dtype=torch.float32)
        twist = env.command_manager.get_term(command_name)
        cmd = twist.command
        tiles = twist.current_tiles()
        if tiles is None:
            return torch.zeros_like(self.count, dtype=torch.float32)
        state = env.scene[site_cfg.name].data
        forward = state.root_link_lin_vel_b[:, 0]
        angular = state.root_link_ang_vel_b
        pushed = env.sim.data.xfrc_applied[:, self.base_id, :3].norm(dim=-1) > 1.0
        eligible = (
            (tiles[1] == 0) & (cmd[:, 0] >= 5.0) & (cmd[:, 1:].abs().amax(dim=1) < 0.1)
            & (state.projected_gravity_b[:, 2] < -0.98) & (angular[:, 2].abs() < 0.5)
            & (state.root_link_lin_vel_b[:, 1].abs() < 0.5)
            & ~pushed & ~env.termination_manager.terminated
        )
        loaded = _wheel_contact_force_mag(env, sensor_name) > self.contact_n
        quat = state.root_link_quat_w[:, None, :].expand(-1, 4, -1)
        axle = quat_apply_inverse(quat.reshape(-1, 4),
                                  state.site_lin_vel_w[:, site_cfg.site_ids].reshape(-1, 3))
        sweep = (forward[:, None] - axle.reshape(-1, 4, 3)[..., 0]).clamp(0, 5.5)
        self.history = torch.roll(self.history, -1, dims=1)
        self.history[:, -1] = torch.stack((loaded, loaded * sweep), dim=1)
        self.count = torch.where(eligible, (self.count + 1).clamp_max(4), 0)
        error = self.history[:, None] - self.windows
        timing = error[..., 0, :].square().mean(dim=(-1, -2))
        sweep_error = (error[..., 1, :] / 5.5).square().mean(dim=(-1, -2))
        match = torch.exp(-4.0 * (timing + sweep_error).amin(dim=1))
        target = cmd[:, 0].clamp(min=5.0, max=self.speed)
        progress = ((forward - 3.5) / (target - 3.5)).clamp(0, 1)
        return fade * (self.count == 4) * progress * match


class cylinder_clearance(ManagerTermBase):
    """Penalize reduced separation along the line between cylinder centers."""

    def __init__(self, cfg, env):
        super().__init__(env)
        reference = json.loads(STRIDE_PATH.read_text(encoding="utf-8"))
        pairs = reference["clearance"]
        model = env.sim.mj_model
        ids = [[model.geom(f"robot/{name}").id for name in pair["geoms"]] for pair in pairs]
        self.ids = torch.tensor(ids, device=env.device)
        self.size = torch.tensor(model.geom_size[ids][..., :2].copy(),
                                 device=env.device, dtype=torch.float32)
        # Warn only in the last 25 mm and leave 5 mm below the measured
        # clean stride if its projected gap is smaller than that.
        self.threshold = torch.tensor([min(0.025, p["projected_min_m"] - 0.005) for p in pairs],
                                      device=env.device)
        self.previous = torch.full((env.num_envs, len(pairs)), float("nan"), device=env.device)

    def reset(self, env_ids=None):
        self.previous[slice(None) if env_ids is None else env_ids] = float("nan")

    def __call__(self, env):
        data = env.sim.data
        pos = data.geom_xpos[:, self.ids]
        axis = data.geom_xmat[:, self.ids].reshape(env.num_envs, -1, 2, 3, 3)[..., 2]
        delta = pos[:, :, 1] - pos[:, :, 0]
        distance = delta.norm(dim=-1)
        direction = delta / distance.clamp_min(1e-6)[..., None]
        cosine = (axis * direction[:, :, None]).sum(dim=-1).abs().clamp_max(1.0)
        radius, half_length = self.size.unbind(dim=-1)
        support = radius * (1 - cosine.square()).sqrt() + half_length * cosine
        gap = distance - support.sum(dim=-1)
        closing = ((self.previous - gap) / 0.02).nan_to_num().clamp(0, 1)
        self.previous.copy_(gap)
        risk = ((self.threshold - gap) / 0.03).clamp(0, 1)
        return (risk.square() * (1 + closing)).amax(dim=1) / 2
