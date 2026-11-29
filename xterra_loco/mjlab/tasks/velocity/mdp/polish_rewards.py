"""Phase4-Polish terms (Codex rounds 36-37, 23 Nov; chosen by the team lead).

xTerra's review meet ranks a deployability gate before speed: no sudden motion when a command arrives, no
nosedive under hard acceleration, command tracking without yawing. The rubric audit of Stab2-250
(``collab/tools/deploy_audit.py``) found a leg-joint acceleration spike of 130-240 rad/s^2 in the first 0.5 s
after a stepped command, a 12-16 deg nose-down dip while launching, 8.8 deg of heading drift in a 0.5 m/s
strafe, and a fall when 10 kg sits 7 cm forward and the command is ramped over 1 s (the launch move then starts
from a 2.8 m/s roll). Three bounded, reset-aware penalties and one reset event:

- ``onset_leg_accel``: leg-joint acceleration for a short window after a translation command STEP;
- ``launch_nose_down``: nose-down pitch beyond a free angle while a launch is in progress;
- ``strafe_heading_error``: heading drift from the start of a pure sideways command;
- ``launch_cohort``: draws the dash lane and its launch profile (step / standing ramp / rolling launch,
  ``commands.dash_profile_value``) before the payload is settled, and loads a share of the ramped launches
  with exactly 10 kg, centred or 7 cm forward.

The two clips on the pitch and heading terms (``clip``) are Claude's addition: Codex's formulas are unbounded
squares, and a robot that is already falling would otherwise add tens of reward units to one step.
"""

from __future__ import annotations

import torch
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .deploy_payload import payload_full_extent_cases

LEG_JOINT_NAMES = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
LAUNCH_CASES = ((0.0, 0.0, 0.14), (0.07, 0.0, 0.14))
"""Whole-robot COM targets of the loaded ramped launches: centred and 7 cm forward, both +14 cm. They are
entries 0 and 1 of ``deploy_payload.FULL_EXTENT_CASES``, so ``env._xt_full_case`` reads the same."""


def _ids(env_ids):
    return slice(None) if env_ids is None else env_ids


class onset_leg_accel(ManagerTermBase):
    """Mean over the leg joints of ``min(|qdd| / norm, clip)^2`` for ``window_s`` after the emitted xy
    command STEPS by at least ``min_step`` m/s between two control steps (a ramp never does; the first
    command after a reset is compared with standing still). ``qdd`` is the control-rate (50 Hz) difference
    of the joint velocity, as in the audit; the first sample of an episode is differenced against the joint
    velocities the reset wrote (Codex round 38: a stepped dash spikes in its very first control step)."""

    def __init__(self, cfg, env):
        super().__init__(env)
        n, dev = env.num_envs, env.device
        self.timer = torch.full((n,), float("inf"), device=dev)
        self.prev_cmd = torch.zeros(n, 2, device=dev)
        self.prev_jv: torch.Tensor | None = None
        self.has_prev = torch.zeros(n, dtype=torch.bool, device=dev)
        # (entity name, leg joint ids): from the term's resolved ``asset_cfg`` so that the very first reset
        # already caches the reset joint velocities (Codex round 39); otherwise known after the first call.
        self._asset: tuple | None = None
        acfg = (getattr(cfg, "params", None) or {}).get("asset_cfg")
        joints = getattr(acfg, "joint_ids", None)
        if acfg is not None and joints is not None and not isinstance(joints, slice):
            self._asset = (acfg.name, joints)

    def reset(self, env_ids=None):
        i = _ids(env_ids)
        self.timer[i] = float("inf")
        self.prev_cmd[i] = 0.0
        self.has_prev[i] = False
        if self._asset is not None:
            name, joints = self._asset
            jv = self._env.scene[name].data.joint_vel
            if self.prev_jv is None:
                self.prev_jv = jv[:, joints].clone()
            self.prev_jv[i] = jv[i][:, joints]
            self.has_prev[i] = True

    def __call__(self, env, command_name, asset_cfg=SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
                 window_s: float = 0.5, min_step: float = 0.3, norm: float = 120.0, clip: float = 2.0):
        cmd = env.command_manager.get_command(command_name)[:, :2]
        step = torch.linalg.norm(cmd - self.prev_cmd, dim=1) >= min_step
        self.timer = torch.where(step, torch.zeros_like(self.timer), self.timer + env.step_dt)
        self.prev_cmd = cmd.clone()
        jv = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
        self._asset = (asset_cfg.name, asset_cfg.joint_ids)
        if self.prev_jv is None:
            self.prev_jv = jv.clone()
        acc = (jv - self.prev_jv) / env.step_dt
        acc = torch.where(self.has_prev[:, None], acc, torch.zeros_like(acc))
        self.prev_jv = jv.clone()
        self.has_prev[:] = True
        val = ((acc.abs() / norm).clamp(max=clip) ** 2).mean(dim=1)
        return val * (self.timer < window_s)


class launch_nose_down(ManagerTermBase):
    """``min(max(pitch_down - free_deg, 0) / norm_deg, clip)^2`` while a launch is in progress: armed when
    the forward GOAL (``twist.launch_goal_vx``: a dash's latched goal, else the forward command) rises by at
    least ``min_step`` m/s, active through the ramp (``twist.launch_ramp_end_s``) and ``after_s`` more, and
    only while the effective forward target (``target_name``, the capped emitted command) leads the measured
    forward speed by at least ``lead`` m/s. Positive pitch = nose down = ``asin(g_x)``."""

    def __init__(self, cfg, env):
        super().__init__(env)
        n, dev = env.num_envs, env.device
        self.timer = torch.full((n,), float("inf"), device=dev)
        self.window = torch.zeros(n, device=dev)
        self.prev_goal = torch.zeros(n, device=dev)

    def reset(self, env_ids=None):
        i = _ids(env_ids)
        self.timer[i] = float("inf")
        self.window[i] = 0.0
        self.prev_goal[i] = 0.0

    def __call__(self, env, command_name, target_name, free_deg: float = 5.0, norm_deg: float = 10.0,
                 clip: float = 3.0, min_step: float = 0.3, after_s: float = 1.0, lead: float = 0.3,
                 asset_cfg=SceneEntityCfg("robot")):
        term = env.command_manager.get_term(command_name)
        goal = term.launch_goal_vx
        up = (goal - self.prev_goal) >= min_step
        self.timer = torch.where(up, torch.zeros_like(self.timer), self.timer + env.step_dt)
        self.window = torch.where(up, term.launch_ramp_end_s + after_s, self.window)
        self.prev_goal = goal.clone()
        data = env.scene[asset_cfg.name].data
        target = env.command_manager.get_command(target_name)[:, 0]
        active = (self.timer < self.window) & (target - data.root_link_lin_vel_b[:, 0] >= lead)
        pitch = torch.rad2deg(torch.asin(data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)))
        e = ((pitch - free_deg).clamp(min=0.0) / norm_deg).clamp(max=clip)
        return e ** 2 * active


class strafe_heading_error(ManagerTermBase):
    """``min(|heading - heading at segment onset| / norm_deg, clip)^2`` during a pure sideways command
    (|vy| >= ``min_vy``, |vx| <= ``max_vx``, |wz| <= ``max_wz``, not a heading-controlled env). A new
    segment starts when the strafe starts or its command changes; its reference is the heading at the
    previous control step, i.e. before the first action under the new command (Codex round 38). Right after a
    reset there is no previous step and the current heading is used."""

    def __init__(self, cfg, env):
        super().__init__(env)
        n, dev = env.num_envs, env.device
        self.active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.yaw0 = torch.zeros(n, device=dev)
        self.prev_yaw = torch.zeros(n, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.prev_cmd = torch.zeros(n, 3, device=dev)
        acfg = (getattr(cfg, "params", None) or {}).get("asset_cfg")
        self._asset_name = getattr(acfg, "name", "robot")

    def reset(self, env_ids=None):
        i = _ids(env_ids)
        self.active[i] = False
        self.fresh[i] = True
        # Codex round 39: the heading the reset wrote, from the free joint's quaternion in qpos (the derived
        # body poses are refreshed only after the reset), so a strafe that starts at the reset is referenced
        # before its first action too.
        try:
            ent = self._env.scene[self._asset_name].data
            q = ent.data.qpos[:, ent.indexing.free_joint_q_adr[3:7]][i]
            w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            self.prev_yaw[i] = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            self.fresh[i] = False
        except (AttributeError, KeyError, IndexError, TypeError):
            pass

    def __call__(self, env, command_name, norm_deg: float = 10.0, clip: float = 3.0, min_vy: float = 0.05,
                 max_vx: float = 0.05, max_wz: float = 0.02, asset_cfg=SceneEntityCfg("robot")):
        term = env.command_manager.get_term(command_name)
        cmd = term.command
        strafe = ((cmd[:, 1].abs() >= min_vy) & (cmd[:, 0].abs() <= max_vx) & (cmd[:, 2].abs() <= max_wz)
                  & ~term.is_heading_env)
        changed = (cmd - self.prev_cmd).abs().amax(dim=1) > 1e-6
        start = strafe & (~self.active | changed)
        yaw = env.scene[asset_cfg.name].data.heading_w
        self.yaw0 = torch.where(start, torch.where(self.fresh, yaw, self.prev_yaw), self.yaw0)
        self.prev_yaw = yaw.clone()
        self.fresh[:] = False
        self.active = strafe.clone()
        self.prev_cmd = cmd.clone()
        d = yaw - self.yaw0
        err = torch.atan2(torch.sin(d), torch.cos(d))
        e = (torch.rad2deg(err).abs() / norm_deg).clamp(max=clip)
        return e ** 2 * strafe


@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat",
                       recompute=RecomputeLevel.set_const)
def launch_cohort(env, env_ids: torch.Tensor | None, command_name: str = "twist", loaded_frac: float = 0.25,
                  cases: tuple[tuple[float, float, float], ...] = LAUNCH_CASES, mass_kg: float = 10.0,
                  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",))) -> None:
    """Reset event, AFTER ``payload_full_cases``: draw the dash lane and launch profile of the resetting envs
    (``twist.preselect_dash``; the command term's own reset, which runs after the events, uses this draw), then
    put exactly ``mass_kg`` at one of ``cases`` (whole-robot COM) on ``loaded_frac`` of the ramped and rolling
    launches. Every other env keeps what the earlier payload events gave it."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    prof = env.command_manager.get_term(command_name).preselect_dash(env_ids)
    ramped = env_ids[prof >= 1]
    pick = ramped[torch.rand(ramped.numel(), device=env.device) < loaded_frac]
    if pick.numel():
        # Codex round 38: an env the 10 % nine-case draw already counted is counted once, as its final case.
        mark = getattr(env, "_xt_full_case", None)
        counts = getattr(env, "_xt_full_case_counts", None)
        if mark is not None and counts is not None:
            old = mark[pick]
            old = old[old >= 0]
            if old.numel():
                counts -= torch.bincount(old, minlength=counts.numel())[: counts.numel()]
        payload_full_extent_cases(env, pick, frac=1.0, mass_kg=mass_kg, cases=cases, asset_cfg=asset_cfg)
