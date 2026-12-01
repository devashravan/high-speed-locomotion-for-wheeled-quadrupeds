"""Training-only course tracking and matched HELD state/action rewards."""

import json
from pathlib import Path

import torch
from mjlab.managers.manager_base import ManagerTermBase

REFERENCE = Path(__file__).resolve().parents[1] / "config/dhav1w/held_action_cycle.json"


class push_settling(ManagerTermBase):
    """Reward consecutive settled samples in the three seconds after a horizontal base shove."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.base = env.sim.mj_model.body("robot/base").id
        self.was_pushed = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.remaining = torch.zeros_like(self.was_pushed, dtype=torch.long)
        self.streak = torch.zeros_like(self.remaining)
        self.horizon = round(3. / env.step_dt)
        self.dwell = round(.5 / env.step_dt)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.was_pushed[ids] = False
        self.remaining[ids] = 0
        self.streak[ids] = 0

    def __call__(self, env, command_name):
        data = env.scene["robot"].data
        pushed = env.sim.data.xfrc_applied[:, self.base, :2].norm(dim=1) >= 200.
        released = self.was_pushed & ~pushed
        self.remaining = torch.where(released, self.horizon, (self.remaining - 1).clamp_min(0))
        self.was_pushed.copy_(pushed)
        active = (self.remaining > 0) & ~pushed & ~env.termination_manager.terminated
        command = env.command_manager.get_command(command_name)
        g = data.projected_gravity_b
        roll = torch.atan2(-g[:, 1], -g[:, 2])
        ratio = torch.stack(((data.root_link_lin_vel_b[:, 1] - command[:, 1]).abs() / .25,
                             (data.root_link_ang_vel_b[:, 2] - command[:, 2]).abs() / .35,
                             roll.abs() / .1745329252), dim=-1).amax(dim=-1)
        self.streak = torch.where(active & (ratio < 1), (self.streak + 1).clamp_max(self.dwell), 0)
        # Retain a learning signal outside the box and pay more for consecutive
        # inside samples. The operator's forward request keeps its existing rewards.
        closeness = 1. / ratio.clamp_min(1.)
        return active * (.5 * closeness + .5 * self.streak / self.dwell)


class straight_course_error(ManagerTermBase):
    """Cross-track distance from the heading at the start of a continuous straight request."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.active = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.origin = torch.zeros(env.num_envs, 2, device=env.device)
        self.normal = torch.zeros_like(self.origin)

    def reset(self, env_ids=None):
        self.active[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env, command_name):
        data = env.scene["robot"].data
        cmd = env.command_manager.get_command(command_name)
        straight = (cmd[:, 0] > 1.) & (cmd[:, 1:].abs().amax(dim=1) < 0.02)
        start = (straight & ~self.active)[:, None]
        xy, yaw = data.root_link_pos_w[:, :2], data.heading_w
        self.origin = torch.where(start, xy, self.origin)
        self.normal = torch.where(start, torch.stack((-yaw.sin(), yaw.cos()), dim=1), self.normal)
        self.active.copy_(straight)
        offset = ((xy - self.origin) * self.normal).sum(dim=1).abs()
        return straight * (offset - 0.15).clamp(0., 3.)


class held_state_action(ManagerTermBase):
    """Score a physically observed position, velocity and action at the same gait phase."""

    def __init__(self, cfg, env):
        super().__init__(env)
        ref = json.loads(REFERENCE.read_text())
        self.leg = [i for i, n in enumerate(ref["joint_names"]) if "wheel" not in n]
        self.pos, self.vel, self.actions = [
            torch.tensor(ref[k], device=env.device, dtype=torch.float32) for k in ("pos", "vel", "action")
        ]
        self.base = env.sim.mj_model.body("robot/base").id

    def __call__(self, env, command_name, asset_cfg, decay_steps):
        fade = max(0., 1. - env.common_step_counter / decay_steps)
        data = env.scene[asset_cfg.name].data
        forward = data.root_link_lin_vel_b[:, 0]
        if fade == 0.:
            return torch.zeros_like(forward)
        term = env.command_manager.get_term(command_name)
        tiles = term.current_tiles()
        if tiles is None:
            return torch.zeros_like(forward)
        cmd = term.command
        enabled = ((tiles[1] == 0) & (cmd[:, 0] >= 6.2) & (cmd[:, 1:].abs().amax(dim=1) < .04)
                   & (data.projected_gravity_b[:, 2] < -.98)
                   & (data.root_link_ang_vel_b[:, 2].abs() < .4)
                   & (data.root_link_lin_vel_b[:, 1].abs() < .4)
                   & (env.sim.data.xfrc_applied[:, self.base, :3].norm(dim=1) < 1.)
                   & ~env.termination_manager.terminated)
        ids = asset_cfg.joint_ids
        angles = (data.joint_pos[:, ids] - data.default_joint_pos[:, ids])[:, self.leg]
        vel = data.joint_vel[:, ids]
        # Equalize units before measuring phase. A static posture only matches the
        # position component. Joint velocities distinguish swing from stance.
        pos_error = ((angles[:, None] - self.pos) / .4).square().mean(-1)
        vel_error = ((vel[:, None] - self.vel) / 12.).square().mean(-1)
        state_error, phase = (pos_error + vel_error).min(dim=1)
        action = env.action_manager.action
        action_error = ((action - self.actions[phase]) / 2.).square().mean(-1)
        progress = ((forward - 4.5) / 2.2).clamp(0., 1.)
        return fade * enabled * progress * torch.exp(-state_error - action_error)
