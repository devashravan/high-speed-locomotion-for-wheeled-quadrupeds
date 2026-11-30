"""Phase16d terms (``docs/phase16d.md``, ``rl/phase16d_model.py``): p16c_2200 continued.

p16c_2200 walks with its legs at low speed and is the most push-robust policy so far (23/23), but:

1. backward is broken (-0.12 m/s at a -1 m/s command) and walking is slow (1.2 m/s at 2 m/s);
2. posture: at speed the front wheels tuck 10 cm behind their hips and the rear wheels trail
   11-21 cm behind theirs (up to 44 cm on blocks), so the support is shifted back and the COM sits
   near the front axle -> a sudden bump tips it over the front wheels (the blocks / uneven falls);
3. the knees hardly move: at 1.5 m/s the rear calves swing +-1.9 deg, the thighs do the stepping;
4. measured speed stalled near 5 m/s (training ceilings 6.25 flat, 4.5 rough).

Terms here:

* ``walk_cap16d`` / ``wheel_walk_excess16d`` / ``gait_imitation16d``: Phase16c's walking cap,
  relaxed (4 rad/s up to 1.5 m/s -> 38 at 3.0 m/s) and floored at 15 rad/s backward.
* ``walk_track16d``: vx tracking paid on its own in the walking band (0.3-2.5 m/s, both directions).
* ``support_centre16d``: the axle midpoint (front pair + rear pair) kept under the COM.
* ``knee_activity16d``: calf (knee) joint swing amplitude rewarded while moving.
* ``knee_imitation16d``: the trot reference's calf trajectory tracked on its own.
* ``Phase16dVelocityCommand``: a backward lane, and a LINE lane: half of the straight segments are
  steered back to their start line by the evaluator's own driver (yaw rate = 2 x heading error to a
  point 2 m ahead on the line, clipped at 1 rad/s), from a random heading / lateral offset.
* ``yaw_follow16d``: yaw-rate error priced above 2 m/s (wobble and missed corrections alike).

Why the yaw block: p16c_2200's off-track failures (8 of 9 non-stacked sweep failures) come from
(a) its own stride yawing it at ~27 deg/s on rough ground (member D's model: 11) and (b) delivering only
~15 % of the line-hold driver's correction at 3-4 m/s: training only turned it up to 2.5 m/s and
never asked for a correction on rough ground at speed. The actor is exactly mirror-equivariant,
so this is not a left/right bias (the drift goes both ways).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import wrap_to_pi

from . import phase14 as p14
from .phase16b import (WHEEL_RADIUS, Phase16bVelocityCommand, Phase16bVelocityCommandCfg, hybrid_reference,
                       motion_gate)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

WALK_WHEEL, WALK_V0, WALK_V1, WHEEL_MAX, WALK_BACK = 4.0, 1.5, 3.0, 38.0, 15.0   # rad/s, m/s, m/s, rad/s, rad/s
COM_X_B = -0.033            # whole-robot COM x in the base frame, standing (dhav1w.xml keyframe)


def walk_cap16d(vx: torch.Tensor, w_walk: float = WALK_WHEEL, v0: float = WALK_V0, v1: float = WALK_V1,
                w_max: float = WHEEL_MAX, w_back: float = WALK_BACK) -> torch.Tensor:
    """Wheel cap [rad/s] for a SIGNED command vx (same formula as the exported policy, walk_mix = 1)."""
    r = ((vx.abs() - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0)
    c = w_walk + (w_max - w_walk) * r
    return torch.where(vx < 0.0, c.clamp(min=w_back), c)


def wheel_walk_excess16d(env: "ManagerBasedRlEnv", wheel_cfg: SceneEntityCfg, command_name: str = "twist",
                         margin: float = 2.0, scale: float = 4.0) -> torch.Tensor:
    """sum over wheels of ((|omega| - cap(vx cmd) - margin) / scale)^2: no coasting above the cap."""
    vx = env.command_manager.get_command(command_name)[:, 0]
    cap = walk_cap16d(vx).unsqueeze(-1)
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids].abs()
    return ((w - cap - margin).clamp(min=0.0) / scale).square().sum(dim=1)


def _reference(env, ref_command: str, clock_command: str, stride_min: float, lift_min: float, v_step: float):
    term = env.command_manager.get_term(clock_command)
    v = env.command_manager.get_command(ref_command)[:, 0]
    v_wheel = walk_cap16d(v) * WHEEL_RADIUS
    f = term.gait_freq(term.command[:, 0])
    dt = float(env.step_dt)
    q_ref = hybrid_reference(term, v, term.gait_phase, f, stride_min, lift_min, v_step, v_wheel)
    q_nxt = hybrid_reference(term, v, term.gait_phase + 2.0 * math.pi * f * dt, f, stride_min, lift_min,
                             v_step, v_wheel)
    q, qd = term.leg_state()
    return v, q_ref, (q_nxt - q_ref) / dt, q, qd


def gait_imitation16d(env: "ManagerBasedRlEnv", ref_command: str = "twist_ref", clock_command: str = "twist",
                      motion_command: str = "twist_target", v_on: float = 0.3, v_full: float = 0.6,
                      yaw_k: float = 1.0, stride_min: float = 0.08, lift_min: float = 0.06, v_step: float = 1.0,
                      v_off0: float = 6.5, v_off1: float = 7.5, k_pos: float = 2.0, k_vel: float = 0.01,
                      w_vel: float = 0.3) -> torch.Tensor:
    """Phase16c's gait imitation with the Phase16d cap, faded out only from 6.5 m/s (Phase16c: 5.5)."""
    v, q_ref, qd_ref, q, qd = _reference(env, ref_command, clock_command, stride_min, lift_min, v_step)
    e_pos = (q_ref - q).square().sum(dim=(-1, -2))
    e_vel = (qd_ref - qd).square().sum(dim=(-1, -2))
    r = (1.0 - w_vel) * torch.exp(-k_pos * e_pos) + w_vel * torch.exp(-k_vel * e_vel)
    fade = 1.0 - ((v.abs() - v_off0) / max(v_off1 - v_off0, 1e-6)).clamp(0.0, 1.0)
    return r * fade * motion_gate(env, motion_command, v_on, v_full, yaw_k)


def knee_imitation16d(env: "ManagerBasedRlEnv", ref_command: str = "twist_ref", clock_command: str = "twist",
                      motion_command: str = "twist_target", v_on: float = 0.3, v_full: float = 0.6,
                      yaw_k: float = 1.0, stride_min: float = 0.08, lift_min: float = 0.06, v_step: float = 1.0,
                      k_pos: float = 8.0, k_vel: float = 0.04, w_vel: float = 0.3) -> torch.Tensor:
    """The reference's CALF (knee) trajectory alone: the swing lift has to come from the knee
    folding, not only from the thigh. exp(-k |calf_ref - calf|^2) summed over the four legs."""
    _, q_ref, qd_ref, q, qd = _reference(env, ref_command, clock_command, stride_min, lift_min, v_step)
    e_pos = (q_ref[..., 2] - q[..., 2]).square().sum(dim=-1)
    e_vel = (qd_ref[..., 2] - qd[..., 2]).square().sum(dim=-1)
    r = (1.0 - w_vel) * torch.exp(-k_pos * e_pos) + w_vel * torch.exp(-k_vel * e_vel)
    return r * motion_gate(env, motion_command, v_on, v_full, yaw_k)


def knee_activity16d(env: "ManagerBasedRlEnv", calf_cfg: SceneEntityCfg, motion_command: str = "twist_target",
                     target_std: float = 0.12, tau_s: float = 0.6, v_on: float = 0.3, v_full: float = 0.6,
                     yaw_k: float = 1.0) -> torch.Tensor:
    """Mean over legs of min(std(calf) / ``target_std``, 1), std from an EMA (time constant ``tau_s``)
    of the calf angle and its square: the knee must actually swing while the robot moves
    (p16c_2200: rear calves +-1.9 deg at 1.5 m/s). Jitter does not pay: it is small in amplitude and
    priced by action_rate / smoothness."""
    q = env.scene[calf_cfg.name].data.joint_pos[:, calf_cfg.joint_ids]
    m1 = getattr(env, "_p16d_calf_m1", None)
    if m1 is None or m1.shape != q.shape:
        m1, m2 = q.clone(), q.square()
    else:
        m2 = env._p16d_calf_m2
    a = min(1.0, float(env.step_dt) / max(tau_s, 1e-6))
    fresh = (env.episode_length_buf <= 1).unsqueeze(-1).expand_as(q)
    m1 = torch.where(fresh, q, m1 + a * (q - m1))
    m2 = torch.where(fresh, q.square(), m2 + a * (q.square() - m2))
    env._p16d_calf_m1, env._p16d_calf_m2 = m1.detach(), m2.detach()
    std = (m2 - m1.square()).clamp(min=0.0).sqrt()
    r = (std / target_std).clamp(max=1.0).mean(dim=1)
    return torch.nan_to_num(r) * motion_gate(env, motion_command, v_on, v_full, yaw_k)


def walk_track16d(env: "ManagerBasedRlEnv", command_name: str = "twist", sigma: float = 0.4,
                  v_lo: float = 0.3, v_hi: float = 2.5, band: float = 0.3) -> torch.Tensor:
    """exp(-(vx - vx_cmd)^2 / sigma^2) in the walking band ``v_lo`` <= |vx_cmd| <= ``v_hi`` (soft edges,
    both directions): p16c_2200 holds 1.2 m/s at a 2 m/s command and -0.12 at -1."""
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    a = cmd.abs()
    gate = ((a - (v_lo - band)) / band).clamp(0.0, 1.0) * ((v_hi + band - a) / band).clamp(0.0, 1.0)
    return torch.exp(-(vx - cmd).square() / (sigma * sigma)) * gate


def yaw_follow16d(env: "ManagerBasedRlEnv", command_name: str = "twist_target", deadband: float = 0.1,
                  v_on: float = 2.0, v_full: float = 3.0) -> torch.Tensor:
    """(|wz - wz_cmd| - deadband)^2 [rad^2/s^2] from ``v_on`` -> ``v_full`` m/s of commanded speed: no
    uncommanded yaw at speed (p16c_2200: 27 deg/s of wobble on rough ground) and corrections that
    actually turn the body (it delivered ~15 % of a 1 rad/s correction at 3-4 m/s)."""
    cmd = env.command_manager.get_command(command_name)
    wz = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    err = ((wz - cmd[:, 2]).abs() - deadband).clamp(min=0.0).square()
    return err * ((cmd[:, 0].abs() - v_on) / max(v_full - v_on, 1e-6)).clamp(0.0, 1.0)


def support_centre16d(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, command_name: str = "twist_target",
                      com_x: float = COM_X_B, deadband: float = 0.03, v_on: float = 0.3,
                      v_full: float = 0.6) -> torch.Tensor:
    """|midpoint(front axles, rear axles) - COM| [m] beyond ``deadband`` while moving.

    Standing: front axles +0.21, rear -0.32, COM -0.03 (base frame) -> centred. p16c_2200 at speed:
    front tucked to +0.13, rear trailing to -0.33 -> the support sits 6 cm behind the COM and a bump
    tips the robot over its front wheels."""
    x = p14.axle_pos_b(env, site_cfg)[..., 0]
    mid = 0.5 * (x[:, 0:2].mean(dim=1) + x[:, 2:4].mean(dim=1))
    off = ((mid - com_x).abs() - deadband).clamp(min=0.0)
    cmd = env.command_manager.get_command(command_name)
    moving = ((cmd[:, :2].norm(dim=1) - v_on) / max(v_full - v_on, 1e-6)).clamp(0.0, 1.0)
    return off * moving


# ================================================================== command: backward lane
class Phase16dVelocityCommand(Phase16bVelocityCommand):
    """Phase16b's command + a backward lane (-``back_vx_max`` .. -``back_vx_min`` m/s, small yaw)."""

    cfg: "Phase16dVelocityCommandCfg"

    def __init__(self, cfg: "Phase16dVelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self.is_back_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.metrics["back_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.is_line_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.metrics["line_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["line_wz_abs"] = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel():
            self._back_lane(env_ids)
            self._line_lane(env_ids)
        self._target_dirty = True

    def _line_lane(self, env_ids: torch.Tensor) -> None:
        """Part of the straight segments become line-hold segments: the start line is offset from the
        robot (heading +-``line_yaw0``, lateral +-``line_y0``) so the driver steers from the first step."""
        self.is_line_env[env_ids] = False
        frac = float(self.cfg.rel_line_envs)
        if frac <= 0.0:
            return
        ids = env_ids[self.is_straight_env[env_ids] & (torch.rand(env_ids.numel(), device=self.device) < frac)]
        if ids.numel() == 0:
            return
        n = ids.numel()
        dyaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * float(self.cfg.line_yaw0)
        dy = (torch.rand(n, device=self.device) * 2.0 - 1.0) * float(self.cfg.line_y0)
        y0 = self.straight_yaw0[ids] + dyaw
        self.straight_yaw0[ids] = y0
        self.straight_pos0[ids, 0] += -torch.sin(y0) * dy
        self.straight_pos0[ids, 1] += torch.cos(y0) * dy
        self.is_line_env[ids] = True

    def _update_command(self) -> None:
        super()._update_command()
        ids = self.is_line_env.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() == 0:
            return
        robot = self.robot
        y0 = self.straight_yaw0[ids]
        d = robot.data.root_link_pos_w[ids, :2] - self.straight_pos0[ids]
        cross = -torch.sin(y0) * d[:, 0] + torch.cos(y0) * d[:, 1]
        target = y0 - torch.atan2(cross, torch.full_like(cross, float(self.cfg.line_lookahead)))
        wz = (float(self.cfg.line_gain) * wrap_to_pi(target - robot.data.heading_w[ids])).clamp(
            -float(self.cfg.line_wz_max), float(self.cfg.line_wz_max))
        self.vel_command_b[ids, 2] = wz
        self.vel_command_w[ids, 2] = wz
        self._target_dirty = True

    def _back_lane(self, env_ids: torch.Tensor) -> None:
        self.is_back_env[env_ids] = False
        frac = float(self.cfg.rel_back_envs)
        if frac <= 0.0:
            return
        free = ~self.is_turn_env[env_ids]
        ids = env_ids[free & (torch.rand(env_ids.numel(), device=self.device) < frac)]
        if ids.numel() == 0:
            return
        n = ids.numel()
        lo, hi = float(self.cfg.back_vx_min), float(self.cfg.back_vx_max)
        vx = -(lo + (hi - lo) * torch.rand(n, device=self.device))
        wz = (torch.rand(n, device=self.device) * 2.0 - 1.0) * float(self.cfg.back_wz_max)
        for k in [k for k, v in vars(self).items() if k.startswith("is_") and k.endswith("_env")
                  and torch.is_tensor(v) and v.dtype == torch.bool and v.shape == (self.num_envs,)]:
            getattr(self, k)[ids] = False
        self.is_back_env[ids] = True
        self.vel_command_b[ids] = 0.0
        self.vel_command_w[ids] = 0.0
        self.vel_command_b[ids, 0] = vx
        self.vel_command_b[ids, 2] = wz
        self.vel_command_w[ids, 0] = vx
        self.vel_command_w[ids, 2] = wz
        self.obs_x[ids] = vx

    def _update_metrics(self) -> None:
        super()._update_metrics()
        n = max(int(self._env.max_episode_length), 1)
        self.metrics["back_frac"] += self.is_back_env.float() / n
        self.metrics["line_frac"] += self.is_line_env.float() / n
        self.metrics["line_wz_abs"] += self.vel_command_b[:, 2].abs() * self.is_line_env.float() / n


@dataclass(kw_only=True)
class Phase16dVelocityCommandCfg(Phase16bVelocityCommandCfg):
    rel_back_envs: float = 0.08
    """Share of resampled segments that are backward segments."""
    back_vx_min: float = 0.3
    back_vx_max: float = 1.2
    back_wz_max: float = 0.3
    rel_line_envs: float = 0.5
    """Share of straight segments that are line-hold segments (the evaluator's ``--heading-hold line``)."""
    line_gain: float = 2.0
    line_lookahead: float = 2.0
    line_wz_max: float = 1.0
    line_yaw0: float = 0.26
    line_y0: float = 0.6

    def build(self, env: "ManagerBasedRlEnv") -> Phase16dVelocityCommand:
        return Phase16dVelocityCommand(self, env)


def upgrade_to_phase16d_command(env_cfg, **overrides) -> Phase16dVelocityCommandCfg:
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old)}
    kw.update(overrides)
    names = {f.name for f in _dc.fields(Phase16dVelocityCommandCfg)}
    new = Phase16dVelocityCommandCfg(**{k: v for k, v in kw.items() if k in names})
    env_cfg.commands["twist"] = new
    return new
