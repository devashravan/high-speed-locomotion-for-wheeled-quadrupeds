"""Phase16g terms (``docs/phase16g.md``): p16f_500 continued, aimed at the launch squat and top speed.

p16f_500 on DOD: 95/98 non-stacked sweep runs, ladder 44/44, but (measured, viewer timeseries):

* launch squat: standing 0.434 m, the command steps 0 -> v and within 0.38 s the body drops
  6.6 / 7.7 / 8.6 / 9.3 cm (v = 4 / 5 / 6 / max), nose down 7 deg: the front thighs swing back
  0.46 -> 0.23 rad and the rear calves fold -1.40 -> -1.91 while the wheels jump to the 39.5 rad/s
  cap in one step. reference sprint drops 2.1-2.4 cm, slowly (0.85 s, by then at 3 m/s). Phase16f's
  height floor sat at 0.37 m, below the stance, so the squat cost nearly nothing. Standing, it
  also rises 3.7 cm and sits back down in the first second.
* top speed: held 4.6-4.9 m/s at 5, 6 and 7 m/s on flat. Wheels: 35.5 rad/s mean at the cap
  (the DC motor has ~3 Nm left there), i.e. ~3.05 m/s; legs add only ~1.5 m/s. the sprint reference: 5.5 m/s with
  wheels at 32 rad/s -> legs ~2.7 m/s, from a slower, longer stride: 3.25 Hz (ours 4.0), front
  thigh swing 45 deg peak-to-peak (ours 19), rear calf 52 (ours 36). Our legs had headroom
  (thigh p95 7.6 of 24.3 rad/s, 0 % torque saturation) but were held back by the leg speed cost
  and taught that a high command does not mean "faster" (full-stick lane: observed up to 7.5,
  rewarded at the tile's limit).

Terms here:

* ``Phase16gVelocityCommand``: Phase16f's lanes, plus
  - honest flat: on the flat tile the command the actor sees IS the command it is rewarded on
    (full-stick and launch lanes included); the rough-tile slow lane stays (rough = slow by feel);
  - launch detection: any jump of the observed forward command by >= ``jump_min`` restarts the
    launch clock (segment changes, not only the standing-start lane) and snapshots the stance
    (ride height, leg joints) the next 1-2 s are judged against.
* ``stance_band16g``: ride height below the launch-time stance (minus 1.5 cm) costs
  quadratically for 2 s after every launch (x4), and at all times on smooth ground against an
  absolute stance (0.43 m); standing, rising above the stance costs too.
* ``launch_lock16g``: for 0.8 s after a launch (fading out), leg joints away from their
  launch-time angles (beyond 0.08 rad), vertical speed and pitch rate cost: the wheels accelerate,
  the legs do not fold.
* ``launch_window16g``: any reward gated to the launch window (wheel action jumps at spin-up).
* ``thigh_swing16g``: thigh swing amplitude (EMA std) up to a speed-dependent target (sprint-reference
  0.20 rad at >= 5 m/s): longer strides.
* ``gait_imitation16g`` / ``knee_imitation16g``: Phase16e's reference with the wheels' real top
  speed (35 rad/s, not 38) so the legs are asked for the push the wheels cannot give, faded from 7.
* ``fast_track16g``: tight (0.5 m/s) speed tracking above 3.5 m/s.
* ``terrain_split16g``: any reward on rough tiles only or smooth tiles only (leg speed cost: strict
  on rough tiles, relaxed on smooth ones).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .phase16b import WHEEL_RADIUS, motion_gate
from .phase16d import walk_cap16d
from .phase16e import _lift, lifted_reference, rough_mask
from .phase16f import ROUGH_16F, Phase16fVelocityCommand, Phase16fVelocityCommandCfg, _rough_table

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

LEG_JOINTS_16G = tuple(f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("thigh", "calf"))
THIGHS_16G = tuple(f"{leg}_thigh_joint" for leg in ("FL", "FR", "RL", "RR"))
STANCE_H_16G = 0.43           # m, standing ride height (p16f_500 0.434, the sprint reference 0.442-0.452)


def _flat_table(env, names_flat=("flat",)) -> torch.Tensor | None:
    return _rough_table(env, names_flat)


# ================================================================== command
class Phase16gVelocityCommand(Phase16fVelocityCommand):
    cfg: "Phase16gVelocityCommandCfg"

    def __init__(self, cfg: "Phase16gVelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.prev_obs_x = torch.zeros(n, device=dev)
        self.launch_h = torch.full((n,), STANCE_H_16G, device=dev)
        self.launch_q: torch.Tensor | None = None
        self.metrics["honest_frac"] = torch.zeros(n, device=dev)
        self.metrics["launch_events"] = torch.zeros(n, device=dev)
        self.is_honest_env = torch.zeros(n, dtype=torch.bool, device=dev)

    # -------------------------------------------------------------- honest flat
    def _honest_flat(self, env_ids: torch.Tensor) -> None:
        self.is_honest_env[env_ids] = False
        if not bool(self.cfg.honest_flat):
            return
        flat = _flat_table(self._env, self.cfg.honest_terrains)
        if flat is None:
            return
        top = float(self.cfg.honest_vx_max)
        sel = flat[env_ids] & self.is_fullstick_env[env_ids] & ~self.is_rough_env[env_ids]
        ids = env_ids[sel]
        if ids.numel():
            v = self.obs_x[ids].clamp(max=top)
            launching = self.is_launch_env[ids]
            # launch lane: the step target equals the step the actor will see
            lid = ids[launching]
            if lid.numel():
                lv = self.launch_obs[lid].clamp(max=top)
                self.launch_obs[lid] = lv
                self.launch_tgt[lid] = lv
            rid = ids[~launching]
            if rid.numel():
                self.vel_command_b[rid, 0] = v[~launching]
                self.vel_command_w[rid, 0] = v[~launching]
                self.obs_x[rid] = v[~launching]
            self.is_honest_env[ids] = True

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel():
            self._honest_flat(env_ids)
        self._target_dirty = True

    # -------------------------------------------------------------- launch detection + snapshot
    def _snapshot(self, ids: torch.Tensor) -> None:
        env = self._env
        h = env.scene[self.cfg.height_sensor_name].data.heights.mean(dim=1)
        self.launch_h[ids] = h[ids].clamp(0.30, 0.50)
        robot = env.scene["robot"]
        if self.launch_q is None:
            self._leg_ids = robot.find_joints(list(LEG_JOINTS_16G), preserve_order=True)[0]
            self.launch_q = robot.data.joint_pos[:, self._leg_ids].clone()
        self.launch_q[ids] = robot.data.joint_pos[ids][:, self._leg_ids]

    def _update_command(self) -> None:
        t_before = self.launch_t.clone()
        super()._update_command()
        obs = self.command[:, 0]
        jump = (obs - self.prev_obs_x) >= float(self.cfg.jump_min)
        fresh = self._env.episode_length_buf <= 1
        jump &= ~fresh
        # Phase16f's launch lane: its step happens when launch_t crosses 0
        lane = (t_before < 0.0) & (self.launch_t >= 0.0)
        go = jump | lane
        if bool(go.any()):
            ids = go.nonzero(as_tuple=False).squeeze(-1)
            self.launch_t[ids] = 0.0
            self._snapshot(ids)
            self.metrics["launch_events"][ids] += 1.0
        # standing (zero command): keep the snapshot on the current stance
        still = (obs.abs() < 0.1) & (self.launch_t < 0.0) | fresh
        if bool(still.any()):
            self._snapshot(still.nonzero(as_tuple=False).squeeze(-1))
        self.prev_obs_x = obs.clone()

    def reset(self, env_ids=None):
        ids = env_ids if env_ids is not None else torch.arange(self.num_envs, device=self.device)
        if not torch.is_tensor(ids):
            ids = torch.as_tensor(ids, device=self.device)
        # a new episode carries no launch over (Phase16f's launch lane sets its own clock in reset)
        self.launch_t[ids] = 1.0e3
        self.prev_obs_x[ids] = 0.0
        return super().reset(env_ids)

    def _update_metrics(self) -> None:
        super()._update_metrics()
        n = max(int(self._env.max_episode_length), 1)
        self.metrics["honest_frac"] += self.is_honest_env.float() / n


@dataclass(kw_only=True)
class Phase16gVelocityCommandCfg(Phase16fVelocityCommandCfg):
    honest_flat: bool = True
    """On the flat tile the observed forward command is the rewarded one."""
    honest_terrains: tuple = ("flat",)
    honest_vx_max: float = 7.0
    jump_min: float = 1.5
    """An observed forward command step >= this (m/s) counts as a launch."""
    height_sensor_name: str = "base_clearance"

    def build(self, env: "ManagerBasedRlEnv") -> Phase16gVelocityCommand:
        return Phase16gVelocityCommand(self, env)


def upgrade_to_phase16g_command(env_cfg, **overrides) -> Phase16gVelocityCommandCfg:
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old)}
    kw.update(overrides)
    names = {f.name for f in _dc.fields(Phase16gVelocityCommandCfg)}
    new = Phase16gVelocityCommandCfg(**{k: v for k, v in kw.items() if k in names})
    env_cfg.commands["twist"] = new
    return new


# ================================================================== launch / stance
def _launch_gate(env, command_name: str, window_s: float, fade: bool) -> torch.Tensor:
    term = env.command_manager.get_term(command_name)
    t = term.since_launch() if hasattr(term, "since_launch") else torch.full((env.num_envs,), 1e3, device=env.device)
    inside = (t >= 0.0) & (t < float(window_s))
    g = inside.float()
    if fade:
        g = g * (1.0 - (t / max(float(window_s), 1e-6))).clamp(0.0, 1.0)
    return g


def _upright(env) -> torch.Tensor:
    return (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7


def stance_band16g(env: "ManagerBasedRlEnv", height_sensor_name: str = "base_clearance", command_name: str = "twist",
                   band: float = 0.015, scale: float = 0.03, launch_s: float = 2.0, launch_gain: float = 4.0,
                   h_stance: float = STANCE_H_16G, smooth_gain: float = 1.0, up_band: float = 0.02) -> torch.Tensor:
    """Ride height below the stance (minus ``band``), ((drop) / ``scale``)^2:

    * for ``launch_s`` after a launch, against the height snapshotted at the launch (x ``launch_gain``),
      on every tile;
    * otherwise, on smooth tiles only, against ``h_stance`` (x ``smooth_gain``);
    * standing (|observed vx| < 0.1, no launch running): rising more than ``up_band`` above the
      stance costs as well (the 3.7 cm rise-and-settle of the first second)."""
    term = env.command_manager.get_term(command_name)
    h = env.scene[height_sensor_name].data.heights.mean(dim=1)
    t = term.since_launch()
    in_launch = (t >= 0.0) & (t < float(launch_s))
    ref = torch.where(in_launch, term.launch_h, torch.full_like(h, float(h_stance)))
    drop = ((ref - float(band) - h).clamp(min=0.0) / float(scale)).square().clamp(max=25.0)
    smooth = ~rough_mask(env, ROUGH_16F)
    gain = torch.where(in_launch, torch.full_like(h, float(launch_gain)),
                       torch.where(smooth, torch.full_like(h, float(smooth_gain)), torch.zeros_like(h)))
    pen = drop * gain
    standing = (term.command[:, 0].abs() < 0.1) & (term.command[:, 2].abs() < 0.1) & ~in_launch
    rise = ((h - float(h_stance) - float(up_band)).clamp(min=0.0) / float(scale)).square().clamp(max=25.0)
    pen = pen + rise * standing.float()
    return torch.nan_to_num(pen * _upright(env), nan=0.0)


def launch_lock16g(env: "ManagerBasedRlEnv", command_name: str = "twist", window_s: float = 0.8,
                   q_free: float = 0.08, q_scale: float = 0.10, vz_scale: float = 0.15,
                   wy_scale: float = 0.5) -> torch.Tensor:
    """For ``window_s`` after a launch (fading 1 -> 0): leg joints (thigh, calf) away from their
    launch-time angles beyond ``q_free`` rad, ((|dq| - q_free) / q_scale)^2 summed, plus
    (vz / ``vz_scale``)^2 and (pitch rate / ``wy_scale``)^2. p16f_500: front thigh -0.23 rad,
    rear calf -0.51 rad, 0.2 m/s down and 7 deg nose-down within 0.38 s."""
    term = env.command_manager.get_term(command_name)
    g = _launch_gate(env, command_name, window_s, fade=True)
    if term.launch_q is None or not bool((g > 0).any()):
        return torch.zeros(env.num_envs, device=env.device)
    robot = env.scene["robot"]
    q = robot.data.joint_pos[:, term._leg_ids]
    dq = ((q - term.launch_q).abs() - float(q_free)).clamp(min=0.0) / float(q_scale)
    vz = robot.data.root_link_lin_vel_b[:, 2] / float(vz_scale)
    wy = robot.data.root_link_ang_vel_b[:, 1] / float(wy_scale)
    pen = dq.square().sum(dim=1).clamp(max=40.0) + vz.square().clamp(max=10.0) + wy.square().clamp(max=10.0)
    return torch.nan_to_num(pen * g * _upright(env), nan=0.0)


def launch_window16g(env: "ManagerBasedRlEnv", inner, inner_params: dict | None = None, command_name: str = "twist",
                     window_s: float = 1.0, fade: bool = True) -> torch.Tensor:
    """``inner(env, **inner_params)`` inside the launch window only (fading over ``window_s``)."""
    r = inner(env, **(inner_params or {}))
    return r * _launch_gate(env, command_name, window_s, fade)


def terrain_split16g(env: "ManagerBasedRlEnv", inner, inner_params: dict | None = None,
                     rough: bool = True) -> torch.Tensor:
    """``inner(env, **inner_params)`` on rough tiles only (``rough``) or on the others only."""
    r = inner(env, **(inner_params or {}))
    m = rough_mask(env, ROUGH_16F)
    return r * (m if rough else ~m).float()


# ================================================================== legs: stride + reference
def thigh_swing16g(env: "ManagerBasedRlEnv", thigh_cfg: SceneEntityCfg, command_name: str = "twist_target",
                   std_lo: float = 0.05, std_hi: float = 0.20, v_lo: float = 2.0, v_hi: float = 5.0,
                   tau_s: float = 0.6, v_on: float = 2.0, v_full: float = 3.0) -> torch.Tensor:
    """Mean over legs of min(std(thigh) / target, 1), target rising ``std_lo`` -> ``std_hi`` rad
    from ``v_lo`` to ``v_hi`` m/s of commanded speed; std from an EMA. the sprint reference at 5.5 m/s: front thigh
    45 deg peak-to-peak (std ~0.28 rad), p16f_500 19 deg (~0.12)."""
    q = env.scene[thigh_cfg.name].data.joint_pos[:, thigh_cfg.joint_ids]
    m1 = getattr(env, "_p16g_th_m1", None)
    if m1 is None or m1.shape != q.shape:
        m1, m2 = q.clone(), q.square()
    else:
        m2 = env._p16g_th_m2
    a = min(1.0, float(env.step_dt) / max(tau_s, 1e-6))
    fresh = (env.episode_length_buf <= 1).unsqueeze(-1).expand_as(q)
    m1 = torch.where(fresh, q, m1 + a * (q - m1))
    m2 = torch.where(fresh, q.square(), m2 + a * (q.square() - m2))
    env._p16g_th_m1, env._p16g_th_m2 = m1.detach(), m2.detach()
    std = (m2 - m1.square()).clamp(min=0.0).sqrt()
    v = env.command_manager.get_command(command_name)[:, 0].abs()
    r = ((v - v_lo) / max(v_hi - v_lo, 1e-6)).clamp(0.0, 1.0)
    target = (std_lo + (std_hi - std_lo) * r).unsqueeze(-1)
    out = (std / target).clamp(max=1.0).mean(dim=1)
    gate = ((v - v_on) / max(v_full - v_on, 1e-6)).clamp(0.0, 1.0)
    return torch.nan_to_num(out) * gate


def _reference16g(env, ref_command, clock_command, stride_min, lift_min, lift_rough, lift_v0, lift_v1, v_step,
                  wheel_top):
    term = env.command_manager.get_term(clock_command)
    v = env.command_manager.get_command(ref_command)[:, 0]
    v_wheel = walk_cap16d(v, w_max=float(wheel_top)) * WHEEL_RADIUS
    lift = _lift(env, v, lift_min, lift_rough, lift_v0, lift_v1)
    f = term.gait_freq(term.command[:, 0])
    dt = float(env.step_dt)
    q_ref = lifted_reference(term, v, term.gait_phase, f, stride_min, lift, v_step, v_wheel)
    q_nxt = lifted_reference(term, v, term.gait_phase + 2.0 * math.pi * f * dt, f, stride_min, lift, v_step, v_wheel)
    q, qd = term.leg_state()
    return v, q_ref, (q_nxt - q_ref) / dt, q, qd


def gait_imitation16g(env: "ManagerBasedRlEnv", ref_command: str = "twist_ref", clock_command: str = "twist",
                      motion_command: str = "twist_target", v_on: float = 0.3, v_full: float = 0.6,
                      yaw_k: float = 1.0, stride_min: float = 0.08, lift_min: float = 0.06,
                      lift_rough: float = 0.11, lift_v0: float = 1.0, lift_v1: float = 2.0, v_step: float = 1.0,
                      v_off0: float = 7.0, v_off1: float = 8.0, k_pos: float = 2.0, k_vel: float = 0.01,
                      w_vel: float = 0.3, wheel_top: float = 35.0) -> torch.Tensor:
    """Phase16e's gait imitation; the leg push is what the wheels cannot give at ``wheel_top`` rad/s."""
    v, q_ref, qd_ref, q, qd = _reference16g(env, ref_command, clock_command, stride_min, lift_min, lift_rough,
                                            lift_v0, lift_v1, v_step, wheel_top)
    e_pos = (q_ref - q).square().sum(dim=(-1, -2))
    e_vel = (qd_ref - qd).square().sum(dim=(-1, -2))
    r = (1.0 - w_vel) * torch.exp(-k_pos * e_pos) + w_vel * torch.exp(-k_vel * e_vel)
    fade = 1.0 - ((v.abs() - v_off0) / max(v_off1 - v_off0, 1e-6)).clamp(0.0, 1.0)
    return r * fade * motion_gate(env, motion_command, v_on, v_full, yaw_k)


def knee_imitation16g(env: "ManagerBasedRlEnv", ref_command: str = "twist_ref", clock_command: str = "twist",
                      motion_command: str = "twist_target", v_on: float = 0.3, v_full: float = 0.6,
                      yaw_k: float = 1.0, stride_min: float = 0.08, lift_min: float = 0.06,
                      lift_rough: float = 0.11, lift_v0: float = 1.0, lift_v1: float = 2.0, v_step: float = 1.0,
                      k_pos: float = 8.0, k_vel: float = 0.04, w_vel: float = 0.3,
                      wheel_top: float = 35.0) -> torch.Tensor:
    """Phase16e's calf imitation with the same reference."""
    _, q_ref, qd_ref, q, qd = _reference16g(env, ref_command, clock_command, stride_min, lift_min, lift_rough,
                                            lift_v0, lift_v1, v_step, wheel_top)
    e_pos = (q_ref[..., 2] - q[..., 2]).square().sum(dim=-1)
    e_vel = (qd_ref[..., 2] - qd[..., 2]).square().sum(dim=-1)
    r = (1.0 - w_vel) * torch.exp(-k_pos * e_pos) + w_vel * torch.exp(-k_vel * e_vel)
    return r * motion_gate(env, motion_command, v_on, v_full, yaw_k)


def fast_track16g(env: "ManagerBasedRlEnv", command_name: str = "twist_target", sigma: float = 0.5,
                  v_on: float = 3.0, v_full: float = 3.5) -> torch.Tensor:
    """exp(-(vx - vx_target)^2 / sigma^2) from ``v_on`` -> ``v_full`` m/s of target: the base tracking
    tolerance grows to 1.25 m/s at speed, so 1 m/s short at 6 m/s still paid half."""
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    gate = ((cmd - v_on) / max(v_full - v_on, 1e-6)).clamp(0.0, 1.0)
    return torch.exp(-(vx - cmd).square() / (sigma * sigma)) * gate
