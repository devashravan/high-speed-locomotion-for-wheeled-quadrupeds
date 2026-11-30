"""Phase16b: p16_1000 continued, with its posture / leg-use / wheel-speed problems fixed (``docs/phase16b.md``).

What the user saw in the MuJoCo viewer, and what the battery measured on p16_1000 (latest evaluator):

* wheels above 40 rad/s for 32 % (4 m/s) to 54 % (5-6 m/s) of the time, peak 41.5 rad/s. XTerra's
  hardware cuts the joint / wheel states over to base states above 40 rad/s. Cause: the wheel
  feed-forward (cmd / R) asks ~58 rad/s at 5 m/s, the 45 rad/s clip cuts it, and the wheels run
  torque-saturated at whatever speed they reach;
* legs frozen at 1-3 m/s (0.1 deg of thigh/calf motion): pure rolling until the rolling limit,
  because every gait term is gated on above 3 m/s and every gait-shaping penalty is full below it;
* yaw at 1.5 rad/s: wheels only, legs twitching at random, 23-29 deg/s of body shake;
* nose-down at speed and in turns (+3 to +5 deg), front hips adducted ~5 deg at 5-6 m/s.

Fixes (all terms below; the env cfg is ``config/dhav1w/phase16b_env_cfg.py``):

1. Wheel speed: a hard cap on the wheel velocity target INSIDE the policy (``rl/phase16b_model.py``,
   after the feed-forward, exported in the TorchScript file), a quadratic cost from ``soft`` rad/s
   and a CaT soft termination from ``hard`` rad/s on the measured wheel speed.
2. Legs used whenever the robot moves: the motion gate ``m = max(|vx|, yaw_k |wz|)`` turns the
   trot reference / contact clock on from ~0.5 m/s (or ~0.5 rad/s of turning) and relaxes the
   gait-shaping penalties there, instead of from 3 m/s of forward command. The low-speed reference
   is a hybrid step: wheels roll, legs step with a short stride and a small lift.
3. Yaw gait: a turning lane (0-2.5 m/s, 0.5-1.5 rad/s) where the same trot clock steps the legs,
   body shake while turning is priced, and the yaw target is capped at ``a_lat / |vx|``.
4. Posture: nose-down priced at every speed (level to slightly nose-up is free) plus a nose-down
   CaT, and hip ab/adduction priced linearly beyond 2 deg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .phase6_rewards import _resolved
from .phase7b import _smooth_window
from .phase8 import leg_ik, reference_foot
from .phase11 import Phase11VelocityCommand, Phase11VelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

WHEEL_RADIUS = 0.086          # m (dhav1w.xml)


# ================================================================== gates
def motion(env: "ManagerBasedRlEnv", command_name: str = "twist_target", yaw_k: float = 1.0) -> torch.Tensor:
    """``max(|vx|, yaw_k |wz|)`` of a command [m/s]: how much the robot is asked to move."""
    c = env.command_manager.get_command(command_name)
    return torch.maximum(c[:, 0].abs(), yaw_k * c[:, 2].abs())


def motion_gate(env, command_name: str, v_on: float, v_full: float, yaw_k: float = 1.0) -> torch.Tensor:
    return ((motion(env, command_name, yaw_k) - v_on) / max(v_full - v_on, 1e-6)).clamp(0.0, 1.0)


def motion_relaxed(env: "ManagerBasedRlEnv", inner: Callable[..., torch.Tensor], inner_params: dict,
                   command_name: str = "twist_target", v_on: float = 0.5, v_full: float = 1.0,
                   relax: float = 0.6, yaw_k: float = 1.0) -> torch.Tensor:
    """``inner * (1 - relax * motion_gate)``: Phase6's ``speed_relaxed`` / Phase5's ``speed_gated``
    gated on the motion command (forward speed OR turn rate) from ``v_on`` instead of 3 m/s."""
    val = inner(env, **_resolved(env, inner_params))
    return val * (1.0 - relax * motion_gate(env, command_name, v_on, v_full, yaw_k))


# ================================================================== gait (legs at every speed)
def hybrid_reference(term, v_ref: torch.Tensor, phase: torch.Tensor, f: torch.Tensor,
                     stride_min: float, lift_min: float, v_step: float,
                     v_wheel: torch.Tensor | None = None) -> torch.Tensor:
    """Phase8's trot reference [N, 4, (hip, thigh, calf)] with a minimum stride and lift.

    Above the wheels' share (``v_wheel_ref``) the stride is Phase8's push stride. Below it the legs
    still step: stride ``stride_min * clamp(|v| / v_step)`` (0 when turning in place) and lift
    ``lift_min``; the wheels carry the rest of the speed. ``v_wheel`` (per env, Phase16c) replaces
    the fixed wheel share ``cfg.v_wheel_ref``.
    """
    g = term._legs()
    cfg = term.cfg
    va = v_ref.abs()
    push = (va - (float(cfg.v_wheel_ref) if v_wheel is None else v_wheel)).clamp(min=0.0)
    L_push = (push * float(cfg.duty) / f).clamp(max=float(cfg.stride_max))
    L_min = stride_min * (va / max(v_step, 1e-6)).clamp(max=1.0)
    L = torch.maximum(L_push, L_min) * torch.sign(v_ref + 1e-6)       # backward: the stroke reverses
    lift = torch.maximum(float(cfg.swing_lift) * (L_push / 0.08).clamp(max=1.0),
                         torch.full_like(L_push, lift_min))
    L, lift = L.unsqueeze(-1), lift.unsqueeze(-1)
    s = phase.unsqueeze(-1) / (2.0 * math.pi) + g["offsets"]
    dx, dz = reference_foot(s, L, lift, float(cfg.duty))
    centre = g["x0"] * (1.0 - (L.abs() / float(cfg.stride_max)).clamp(max=1.0))
    thigh, calf = leg_ik(centre + dx, g["z0"] + dz)
    hip = g["hip0"].expand_as(thigh)
    return torch.stack((hip, thigh, calf), dim=-1)


def gait_imitation16b(env: "ManagerBasedRlEnv", ref_command: str = "twist_ref", clock_command: str = "twist",
                      motion_command: str = "twist_target", v_on: float = 0.5, v_full: float = 1.0,
                      yaw_k: float = 1.0, stride_min: float = 0.08, lift_min: float = 0.04, v_step: float = 1.0,
                      v_off0: float = 5.5, v_off1: float = 7.0, k_pos: float = 2.0, k_vel: float = 0.01,
                      w_vel: float = 0.3) -> torch.Tensor:
    """IRRL's r_m against :func:`hybrid_reference`, on whenever the robot is asked to move
    (motion gate) and faded out above ``v_off0`` like Phase11 (the leg cannot reach longer strides)."""
    term = env.command_manager.get_term(clock_command)
    v = env.command_manager.get_command(ref_command)[:, 0]
    f = term.gait_freq(term.command[:, 0])
    dt = float(env.step_dt)
    q_ref = hybrid_reference(term, v, term.gait_phase, f, stride_min, lift_min, v_step)
    q_nxt = hybrid_reference(term, v, term.gait_phase + 2.0 * math.pi * f * dt, f, stride_min, lift_min, v_step)
    qd_ref = (q_nxt - q_ref) / dt
    q, qd = term.leg_state()
    e_pos = (q_ref - q).square().sum(dim=(-1, -2))
    e_vel = (qd_ref - qd).square().sum(dim=(-1, -2))
    r = (1.0 - w_vel) * torch.exp(-k_pos * e_pos) + w_vel * torch.exp(-k_vel * e_vel)
    fade = 1.0 - ((v.abs() - v_off0) / max(v_off1 - v_off0, 1e-6)).clamp(0.0, 1.0)
    return r * fade * motion_gate(env, motion_command, v_on, v_full, yaw_k)


def gait_clock_contact16b(env: "ManagerBasedRlEnv", clock_command: str = "twist",
                          motion_command: str = "twist_target", sensor_name: str = "wheels_ground_contact",
                          force_scale: float = 30.0, v_on: float = 0.5, v_full: float = 1.0,
                          yaw_k: float = 1.0) -> torch.Tensor:
    """Phase8's trot contact schedule (stance wheels loaded, swing wheels unloaded, mean 0..1), on
    whenever the robot is asked to move, turning in place included: that is the yaw gait."""
    term = env.command_manager.get_term(clock_command)
    g = term._legs()
    duty = float(term.cfg.duty)
    cyc = (term.gait_phase / (2.0 * math.pi)).unsqueeze(-1) + g["offsets"]
    in_swing = _smooth_window(cyc - duty, 1.0 - duty)
    f = env.scene[sensor_name].data.force
    fz = f.reshape(f.shape[0], -1, 3)[:, :4, 2].abs()
    loaded = 1.0 - torch.exp(-fz / force_scale)
    match = in_swing * (1.0 - loaded) + (1.0 - in_swing) * loaded
    return match.mean(dim=-1) * motion_gate(env, motion_command, v_on, v_full, yaw_k)


# ================================================================== wheel speed (XTerra 40 rad/s)
def wheel_over16b(env: "ManagerBasedRlEnv", wheel_cfg: SceneEntityCfg, soft: float = 34.0,
                  scale: float = 4.0) -> torch.Tensor:
    """sum over wheels of ((|omega| - soft) / scale)^2 above ``soft`` [rad/s]: 0 at 34, 2.25 per
    wheel at 40 (the hardware cut-over)."""
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids].abs()
    return ((w - soft).clamp(min=0.0) / scale).square().sum(dim=1)


def wheel_cat16b(env: "ManagerBasedRlEnv", wheel_cfg: SceneEntityCfg, hard: float = 38.0,
                 span: float = 3.0, p_max: float = 0.05) -> torch.Tensor:
    """Fastest wheel above ``hard`` rad/s as a CaT soft termination (``p_max`` at hard + span),
    merged (max) into ``env._xt_cat_delta`` after Phase16's CaT term."""
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids].abs().max(dim=1).values
    d = p_max * ((w - hard) / max(span, 1e-6)).clamp(0.0, 1.0)
    return _merge_cat(env, d)


def _merge_cat(env, d: torch.Tensor) -> torch.Tensor:
    """Max-merge into the CaT side channel. NaN-safe like Phase7/16's CaT terms: a robot whose
    simulation blew up reads NaN states, and this channel bypasses the reward manager's
    nan_to_num straight into the PPO returns (a NaN here crashed the first two DOD launches)."""
    d = torch.nan_to_num(d, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    prev = getattr(env, "_xt_cat_delta", None)
    if prev is not None and prev.shape == d.shape:
        d = torch.maximum(prev, d)
    d = torch.nan_to_num(d, nan=0.0)
    env._xt_cat_delta = d.detach()
    return d


# ================================================================== posture
def nose_down_rad(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Pitch [rad], + = nose DOWN (projected gravity +x in the body frame)."""
    g = env.scene["robot"].data.projected_gravity_b
    return torch.asin(g[:, 0].clamp(-1.0, 1.0))


def pitch_band16b(env: "ManagerBasedRlEnv", down_free_deg: float = 0.5, up_free_deg: float = 4.0) -> torch.Tensor:
    """Pitch outside [-``up_free_deg``, +``down_free_deg``] (nose-down +) [rad], every speed: level
    or slightly nose-up is free, nose-down and rearing are not."""
    p = nose_down_rad(env)
    return (p - math.radians(down_free_deg)).clamp(min=0.0) + (-p - math.radians(up_free_deg)).clamp(min=0.0)


def nose_cat16b(env: "ManagerBasedRlEnv", free_deg: float = 3.0, scale_deg: float = 6.0,
                p_max: float = 0.05) -> torch.Tensor:
    """Nose-down beyond ``free_deg`` as a CaT soft termination (``p_max`` at free + scale)."""
    down = torch.rad2deg(nose_down_rad(env))
    return _merge_cat(env, p_max * ((down - free_deg) / max(scale_deg, 1e-6)).clamp(0.0, 1.0))


def hip_abs16b(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg, free: float = 0.035) -> torch.Tensor:
    """sum over legs of (|hip| - ``free``)+ [rad]: linear, so 5 deg of adduction costs (Phase15's
    squared ``hip_zero`` priced it at ~0.008 per leg). ``asset_cfg`` must be passed in the params
    (the reward manager resolves joint names only there)."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids].abs()
    return (q - free).clamp(min=0.0).sum(dim=1)


def turn_shake16b(env: "ManagerBasedRlEnv", command_name: str = "twist_target", wz_on: float = 0.3,
                  wz_full: float = 0.6) -> torch.Tensor:
    """Roll / pitch rate^2 [rad^2/s^2] while turning (|yaw target| from ``wz_on`` to ``wz_full``)."""
    w = env.scene["robot"].data.root_link_ang_vel_b[:, :2]
    wz = env.command_manager.get_command(command_name)[:, 2].abs()
    return w.square().sum(dim=1) * ((wz - wz_on) / max(wz_full - wz_on, 1e-6)).clamp(0.0, 1.0)


# ================================================================== command: turning lane
class Phase16bVelocityCommand(Phase11VelocityCommand):
    """Phase11's command + a turning lane (the yaw gait) + a lateral-acceleration cap on the yaw target."""

    cfg: "Phase16bVelocityCommandCfg"

    def __init__(self, cfg: "Phase16bVelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self.is_turn_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.metrics["turn_frac"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def target_command(self) -> torch.Tensor:
        dirty = self._target_dirty
        t = super().target_command
        if dirty:
            a = float(self.cfg.yaw_lat_acc)
            if a > 0.0:
                lim = a / t[:, 0].abs().clamp(min=1e-3)
                t[:, 2] = torch.maximum(torch.minimum(t[:, 2], lim), -lim)
        return t

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel():
            self._turn_lane(env_ids)
        self._target_dirty = True

    def _turn_lane(self, env_ids: torch.Tensor) -> None:
        """Turning segments: forward 0 .. ``turn_vx_max`` (under the tile cap) with a held yaw rate."""
        self.is_turn_env[env_ids] = False
        frac = float(self.cfg.rel_turn_envs)
        if frac <= 0.0:
            return
        ids = env_ids[torch.rand(env_ids.numel(), device=self.device) < frac]
        if ids.numel() == 0:
            return
        n = ids.numel()
        top = torch.full((n,), float(self.cfg.turn_vx_max), device=self.device)
        if self.cap_grid is not None:
            top = torch.minimum(top, self.local_caps_x()[ids].clamp(min=0.0))
        vx = top * torch.rand(n, device=self.device)
        vx = torch.where(torch.rand(n, device=self.device) < float(self.cfg.turn_in_place), torch.zeros_like(vx), vx)
        w0, w1 = self.cfg.turn_wz_range
        wz = (w0 + (w1 - w0) * torch.rand(n, device=self.device)) \
            * torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        for k in [k for k, v in vars(self).items() if k.startswith("is_") and k.endswith("_env")
                  and torch.is_tensor(v) and v.dtype == torch.bool and v.shape == (self.num_envs,)]:
            if k != "is_forward_env":
                getattr(self, k)[ids] = False
        self.is_turn_env[ids] = True
        if hasattr(self, "is_forward_env"):
            self.is_forward_env[ids] = True
        self.vel_command_b[ids] = 0.0
        self.vel_command_w[ids] = 0.0
        self.vel_command_b[ids, 0] = vx
        self.vel_command_b[ids, 2] = wz
        self.vel_command_w[ids, 0] = vx
        self.vel_command_w[ids, 2] = wz
        self.obs_x[ids] = vx

    def _update_metrics(self) -> None:
        super()._update_metrics()
        self.metrics["turn_frac"] += self.is_turn_env.float() / max(int(self._env.max_episode_length), 1)


@dataclass(kw_only=True)
class Phase16bVelocityCommandCfg(Phase11VelocityCommandCfg):
    rel_turn_envs: float = 0.15
    """Share of resampled segments that are turning segments."""
    turn_vx_max: float = 2.5
    turn_in_place: float = 0.3
    """Share of turning segments with vx = 0 (turning on the spot)."""
    turn_wz_range: tuple[float, float] = (0.5, 1.5)
    yaw_lat_acc: float = 4.0
    """Yaw target cap |wz| <= yaw_lat_acc / |vx| [m/s^2] (tipping is ~4 m/s^2); 0 = off."""

    def build(self, env: "ManagerBasedRlEnv") -> Phase16bVelocityCommand:
        return Phase16bVelocityCommand(self, env)


def upgrade_to_phase16b_command(env_cfg, **overrides) -> Phase16bVelocityCommandCfg:
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old)}
    kw.update(overrides)
    names = {f.name for f in _dc.fields(Phase16bVelocityCommandCfg)}
    new = Phase16bVelocityCommandCfg(**{k: v for k, v in kw.items() if k in names})
    env_cfg.commands["twist"] = new
    return new
