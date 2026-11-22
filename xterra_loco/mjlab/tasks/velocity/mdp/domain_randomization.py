"""xTerra-specific domain-randomization event wrappers.

mjlab's stock ``pseudo_inertia`` event draws every selected env from a single
range -- it cannot express a MIXTURE (most envs carrying a randomized payload, a
fixed fraction carrying none at all). This module adds that mixture on top of
``pseudo_inertia`` by splitting ``env_ids`` into two disjoint subsets and calling
the stock function once per subset. It also adds :class:`foot_impulse`, a
transient per-foot force disturbance.

Domain-randomisation magnitudes here are NOT scheduled on the training
iteration: every band applies in full from step 0.

It also holds the two events that let an episode restart at speed
(:func:`record_continue_state`, :func:`continue_from_recorded_state`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.dr import Distribution, pseudo_inertia
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_ZERO_RANGE = (0.0, 0.0)


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
def pseudo_inertia_with_zero_frac(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    alpha_range: tuple[float, float] = (0.0, 0.0),
    t1_range: tuple[float, float] = (0.0, 0.0),
    t2_range: tuple[float, float] = (0.0, 0.0),
    t3_range: tuple[float, float] = (0.0, 0.0),
    zero_frac: float = 0.0,
    fixed_zero: bool = False,
    distribution: Distribution | str = "uniform",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """``pseudo_inertia``, with ``zero_frac`` of ``env_ids`` pinned at nominal inertia.

    A "zero payload" env gets alpha=0 and t1=t2=t3=0 -- the unperturbed trunk,
    not a small draw from the low end of the range -- since a payload is what
    shifts the COM in the first place. The remaining envs are randomized over
    ``alpha_range``/``t*_range`` exactly as
    :func:`mjlab.envs.mdp.dr.pseudo_inertia` would do alone.

    ``fixed_zero=False``: the split is a fresh random permutation each call — one
    draw per run under ``mode="startup"``, but the zero set CHURNS every firing
    under ``mode="interval"``/``"reset"``. ``fixed_zero=True``: the FIRST
    ``round(n * zero_frac)`` of ``env_ids`` are the zero set — deterministic and
    stable across re-fires (the interval event always passes the full fleet in
    the same order), so those envs train nominal-only for the whole run.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    n = env_ids.numel()
    n_zero = round(n * zero_frac)
    if fixed_zero:
        zero_ids = env_ids[:n_zero]
        payload_ids = env_ids[n_zero:]
    else:
        perm = torch.randperm(n, device=env_ids.device)
        zero_ids = env_ids[perm[:n_zero]]
        payload_ids = env_ids[perm[n_zero:]]
    if zero_ids.numel() > 0:
        pseudo_inertia(
            env,
            zero_ids,
            alpha_range=_ZERO_RANGE,
            t1_range=_ZERO_RANGE,
            t2_range=_ZERO_RANGE,
            t3_range=_ZERO_RANGE,
            distribution=distribution,
            asset_cfg=asset_cfg,
        )
    if payload_ids.numel() > 0:
        pseudo_inertia(
            env,
            payload_ids,
            alpha_range=alpha_range,
            t1_range=t1_range,
            t2_range=t2_range,
            t3_range=t3_range,
            distribution=distribution,
            asset_cfg=asset_cfg,
        )


class foot_impulse:
    """Transient random forces on selected bodies.

    Same lifecycle as mjlab's :class:`~mjlab.envs.mdp.events.apply_body_impulse`
    (cooldown -> trigger -> sustain -> expire, per-env timers, wrench zeroed on
    expiry) with ONE deliberate difference:

    * **Magnitude, not per-axis box.** ``apply_body_impulse`` samples each of
      x/y/z uniformly from ``force_range``, so a "75 N" band is really a cube
      whose corner is ``sqrt(3) * 75 = 130`` N and whose sampled direction is
      biased toward the corners. Here the DIRECTION is uniform on the sphere and
      the MAGNITUDE uniform on ``[0, max_force_n]``, so ``max_force_n`` is the
      peak force in newtons and no direction is privileged. Each selected body
      draws independently.

    The full band applies from step 0; the magnitude is not scheduled on the
    training iteration.

    Use with ``mode="step"``. Zero torque is applied: the force acts at each
    body's CoM, which for a wheel is the contact-force line through the axle --
    the intent is an unmodelled shove/slip at the foot, not a spin-up of the
    wheel joint (that is what the wheel actuator's own DR is for).
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        params = cfg.params
        self._asset = env.scene[params["asset_cfg"].name]
        self._body_ids = params["asset_cfg"].body_ids
        self._num_bodies = (
            len(self._body_ids)
            if isinstance(self._body_ids, list)
            else self._asset.num_bodies
        )
        self._device = env.device
        self._step_dt = env.step_dt
        self._num_envs = env.num_envs

        self._cooldown_s: tuple[float, float] = params["cooldown_s"]
        self._time_remaining = torch.zeros(self._num_envs, device=self._device)
        self._active = torch.zeros(
            self._num_envs, device=self._device, dtype=torch.bool
        )
        # Pre-sample a cooldown so nothing fires at t=0 (matches apply_body_impulse).
        self._interval_time_left = self._sample_cooldown(self._num_envs)

    def _sample_cooldown(self, n: int) -> torch.Tensor:
        low, high = self._cooldown_s
        return torch.rand(n, device=self._device) * (high - low) + low

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        max_force_n: float,
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
    ) -> None:
        """Tick impulse state: expire what is done, trigger what is eligible.

        Args:
          env: Unused -- state lives on the instance.
          env_ids: Unused -- step events always tick every env.
          asset_cfg: Entity and body selection; ``body_ids`` picks the feet.
          max_force_n: Peak force magnitude (N).
          duration_s: ``(min, max)`` uniform sustain duration, seconds.
          cooldown_s: ``(min, max)`` uniform silence between impulses, seconds.
            Captured at init; the kwarg here is unused (same as mjlab's term).
        """
        del env, env_ids, asset_cfg, cooldown_s  # Unused at call time.
        dt = self._step_dt

        self._time_remaining[self._active] -= dt

        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            expired_ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros(
                (len(expired_ids), self._num_bodies, 3), device=self._device
            )
            self._asset.write_external_wrench_to_sim(
                zeros, zeros, env_ids=expired_ids, body_ids=self._body_ids
            )
            self._active[expired_ids] = False
            self._time_remaining[expired_ids] = 0.0
            self._interval_time_left[expired_ids] = self._sample_cooldown(
                len(expired_ids)
            )

        self._interval_time_left -= dt

        eligible = (~self._active) & (self._interval_time_left <= 0)
        if not eligible.any():
            return

        trigger_ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(trigger_ids)
        size = (n, self._num_bodies, 3)

        # Uniform direction on the sphere: normalized isotropic Gaussian. The
        # 1e-8 floor guards the (astronomically unlikely) zero draw.
        direction = torch.randn(size, device=self._device)
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        magnitude = torch.rand(
            (n, self._num_bodies, 1), device=self._device
        ) * max_force_n
        forces = direction * magnitude
        torques = torch.zeros_like(forces)

        self._asset.write_external_wrench_to_sim(
            forces, torques, env_ids=trigger_ids, body_ids=self._body_ids
        )

        dur_low, dur_high = duration_s
        self._time_remaining[trigger_ids] = (
            torch.rand(n, device=self._device) * (dur_high - dur_low) + dur_low
        )
        self._active[trigger_ids] = True
        self._interval_time_left[trigger_ids] = self._sample_cooldown(n)


from mjlab.envs.mdp.events import apply_body_impulse as _apply_body_impulse  # noqa: E402


class horizontal_push_impulse(_apply_body_impulse):
    """The PS push as a FORCE: ``|F|`` N in a random horizontal direction for
    ``duration_s``, on the base COM, every ``cooldown_s``.

    The PS disturbance is "a lateral push of 250 N for 0.1 s", i.e. 25 N*s of
    impulse. ``push_by_setting_velocity`` instead adds a fixed velocity to the
    root, the same whatever the robot weighs, so it cannot represent it: the
    PS push changes the speed of the bare 22.9 kg robot by 1.09 m/s and of
    the robot with 11 kg on top by 0.74 m/s. A force lets the physics (mass,
    payload, contacts) set the response. mjlab's ``apply_body_impulse`` draws
    every force COMPONENT from one range (z included), so this subclass draws
    a magnitude and a horizontal heading instead; timers, reset and debug
    arrows are inherited. Use with ``mode="step"``.
    """

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        force_magnitude: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
    ) -> None:
        del env, env_ids, asset_cfg, cooldown_s  # cooldown is captured at init
        dt = self._step_dt
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._sample_cooldown(len(ids))

        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        lo, hi = force_magnitude
        mag = lo + torch.rand(n, device=self._device) * (hi - lo)
        heading = torch.rand(n, device=self._device) * (2.0 * torch.pi)
        forces = torch.zeros((n, self._num_bodies, 3), device=self._device)
        forces[:, :, 0] = (mag * torch.cos(heading)).unsqueeze(1)
        forces[:, :, 1] = (mag * torch.sin(heading)).unsqueeze(1)
        torques = torch.zeros_like(forces)
        self._asset.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=self._body_ids)
        d_lo, d_hi = duration_s
        self._time_remaining[ids] = d_lo + torch.rand(n, device=self._device) * (d_hi - d_lo)
        self._active[ids] = True
        self._interval_time_left[ids] = self._sample_cooldown(n)


class constant_yaw_moment:
    """Episode-long torque about the base z axis: an unmodelled yaw moment.

    Why: model_7299 drives with a lopsided rear stance (RL hip splayed, RR not;
    RR wheel commanded ~0.8 raw faster). In MuJoCo-Warp that stance runs
    straight, so training never had a steady yaw disturbance and the policy
    never learned to null one; in plain MuJoCo (the evaluator's sim) the same
    stance yaws +0.09 rad/s at 3 m/s and the policy leaves it uncorrected
    (commanded -0.09 rad/s, it turned +0.03). A per-episode constant torque
    forces the gyro loop to be closed with integral-like action.

    Per episode: tau_z ~ U(torque_range), set to 0 in ``zero_frac`` of the
    envs. Use with ``mode="step"`` AFTER the push event: it rewrites only the
    torque part of the base wrench every step, so a push (which zeroes the
    whole wrench when it expires) never switches it off, and the push force
    is left untouched. World z ~ body z for small roll/pitch.
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        params = cfg.params
        self._asset = env.scene[params["asset_cfg"].name]
        self._body_ids = params["asset_cfg"].body_ids
        self._num_bodies = (
            len(self._body_ids) if isinstance(self._body_ids, list) else self._asset.num_bodies
        )
        self._tz = torch.zeros(env.num_envs, device=env.device)

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        torque_range: tuple[float, float],
        zero_frac: float,
        asset_cfg: SceneEntityCfg,
    ) -> None:
        del env_ids, asset_cfg
        fresh = env.episode_length_buf <= 1
        if fresh.any():
            n = int(fresh.sum())
            lo, hi = torque_range
            tz = lo + torch.rand(n, device=self._tz.device) * (hi - lo)
            tz *= (torch.rand(n, device=self._tz.device) >= zero_frac).float()
            self._tz[fresh] = tz
        torques = torch.zeros((env.num_envs, self._num_bodies, 3), device=self._tz.device)
        torques[:, :, 2] = self._tz.unsqueeze(1)
        # forces=None: leave the push force alone, rewrite the torque only.
        self._asset.write_external_wrench_to_sim(None, torques, body_ids=self._body_ids)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Restart at speed                                                            #
# --------------------------------------------------------------------------- #
def record_continue_state(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
) -> None:
    """Snapshot every env's state for :func:`continue_from_recorded_state`.

    Use with ``mode="step"``. A reset event cannot read the state the episode
    ended in: ``ManagerBasedRlEnv._reset_idx`` calls ``sim.reset`` before the
    reset events. Step events run after the step's single ``sim.forward()``, so
    the snapshot is consistent and at most one policy step (20 ms) older than
    the final state. Stored on ``env._xt_cont_*``. ``asset_cfg.site_ids`` selects
    the wheel-axle sites; the lowest one fixes the spawn height on restore.
    """
    del env_ids  # step events always see every env
    asset = env.scene[asset_cfg.name]
    d = asset.data
    pos = d.root_link_pos_w
    env._xt_cont_pos = pos.clone()
    env._xt_cont_quat = d.root_link_quat_w.clone()
    env._xt_cont_lin_vel_w = d.root_link_lin_vel_w.clone()
    env._xt_cont_ang_vel_w = d.root_link_ang_vel_w.clone()
    env._xt_cont_vx_b = d.root_link_lin_vel_b[:, 0].clone()
    env._xt_cont_joint_pos = d.joint_pos.clone()
    env._xt_cont_joint_vel = d.joint_vel.clone()
    # Base height over the lowest wheel axle (world z), for the restore height.
    env._xt_cont_rise = pos[:, 2] - d.site_pos_w[:, asset_cfg.site_ids, 2].min(dim=1).values


def continue_from_recorded_state(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    prob: float = 0.25,
    xy_range: tuple[float, float] = (-0.5, 0.5),
    wheel_radius: float = 0.086,
    z_margin: float = 0.02,
) -> None:
    """Restart a share of timed-out episodes from the state they ended in.

    Use with ``mode="reset"``, AFTER ``reset_base`` / ``reset_robot_joints`` (it
    overwrites what they wrote), with :func:`record_continue_state` as a step
    event. Hound (Shin et al.) starts 25 % of its episodes from the previous
    episode's final state, so the policy keeps meeting the running state
    instead of spending most of its experience accelerating from rest.

    Per resetting env: if the episode timed out (not a failure) and
    ``U(0, 1) < prob``, the recorded orientation, root velocities and joint
    state are written back unchanged; only the position moves, to the new spawn
    (``env_origins`` + ``U(xy_range)`` in x and y, as ``reset_base`` draws it)
    with the lowest wheel ``z_margin`` above the spawn origin's ground. On flat
    ground this is an exact translation of the old state.

    Writes ``env._xt_continued`` (bool) and ``env._xt_continue_vx`` (forward
    body speed, m/s) for every resetting env; :class:`XTerraRunVelocityCommand`
    reads them in the same reset to keep the first command near that speed.
    """
    n = env.num_envs
    if getattr(env, "_xt_continued", None) is None:
        env._xt_continued = torch.zeros(n, dtype=torch.bool, device=env.device)
        env._xt_continue_vx = torch.zeros(n, device=env.device)
    env._xt_continued[env_ids] = False
    env._xt_continue_vx[env_ids] = 0.0
    if getattr(env, "_xt_cont_pos", None) is None or env.common_step_counter == 0:
        return

    tm = env.termination_manager
    pick = tm.time_outs[env_ids] & ~tm.terminated[env_ids]
    pick &= torch.rand(env_ids.numel(), device=env.device) < prob
    ids = env_ids[pick]
    if ids.numel() == 0:
        return

    asset = env.scene[asset_cfg.name]
    m = ids.numel()
    lo, hi = xy_range
    pos = env.scene.env_origins[ids].clone()
    pos[:, :2] += lo + torch.rand(m, 2, device=env.device) * (hi - lo)
    pos[:, 2] += env._xt_cont_rise[ids] + wheel_radius + z_margin
    pose = torch.cat([pos, env._xt_cont_quat[ids]], dim=-1)
    vel = torch.cat([env._xt_cont_lin_vel_w[ids], env._xt_cont_ang_vel_w[ids]], dim=-1)
    asset.write_root_link_pose_to_sim(pose, env_ids=ids)
    asset.write_root_link_velocity_to_sim(vel, env_ids=ids)
    asset.write_joint_state_to_sim(
        env._xt_cont_joint_pos[ids], env._xt_cont_joint_vel[ids], env_ids=ids
    )
    env._xt_continued[ids] = True
    env._xt_continue_vx[ids] = env._xt_cont_vx_b[ids]



class speed_scaled_push_impulse(horizontal_push_impulse):
    """:class:`horizontal_push_impulse` whose force shrinks at running
    commands: ``|F| x (1 - push_relax * g)``, with ``g`` the forward-command
    speed gate (0 up to ``v0``, 1 from ``v1``; ``rewards.speed_gate``).

    The stride runs froze their speed cap on at-cap falls (~12 % against the
    8 % raise bar), not on tracking. A full 150-250 N shove in the middle of a
    4-5 m/s stride is a harder task than the standing / rolling push the
    stability gate checks, so pushes keep their full size below ``v0`` and are
    scaled down only in the running regime. Use with ``mode="step"`` in place
    of ``horizontal_push_impulse``.
    """

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        force_magnitude: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
        command_name: str = "twist",
        push_relax: float = 0.5,
        v0: float = 3.2,
        v1: float = 4.2,
    ) -> None:
        from .rewards import speed_gate

        del env_ids, asset_cfg, cooldown_s  # cooldown is captured at init
        dt = self._step_dt
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._sample_cooldown(len(ids))

        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        lo, hi = force_magnitude
        mag = lo + torch.rand(n, device=self._device) * (hi - lo)
        mag = mag * (1.0 - push_relax * speed_gate(env, command_name, v0, v1)[ids])
        heading = torch.rand(n, device=self._device) * (2.0 * torch.pi)
        forces = torch.zeros((n, self._num_bodies, 3), device=self._device)
        forces[:, :, 0] = (mag * torch.cos(heading)).unsqueeze(1)
        forces[:, :, 1] = (mag * torch.sin(heading)).unsqueeze(1)
        torques = torch.zeros_like(forces)
        self._asset.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=self._body_ids)
        d_lo, d_hi = duration_s
        self._time_remaining[ids] = d_lo + torch.rand(n, device=self._device) * (d_hi - d_lo)
        self._active[ids] = True
        self._interval_time_left[ids] = self._sample_cooldown(n)


class ramped_speed_push_impulse(speed_scaled_push_impulse):
    """:class:`speed_scaled_push_impulse` whose running-push relaxation is
    walked back to 0 during training: ``push_relax`` starts at
    ``push_relax_start`` and drops linearly to 0 over ``ramp_steps`` env steps,
    counted only while the speed exam's at-cap fall fraction
    (``env._xt_speed_fall_frac``) is below ``max_fall_frac`` (or not measured
    yet). The stability gate pushes 250 N at standing, mid and high speed;
    stride2 trained its running pushes at half size (75-125 N).
    ``env._xt_push_relax`` holds the current value (logged as
    ``speed_levels/push_relax`` by :func:`curriculums.speed_from_tracking_stride3`)."""

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        force_magnitude: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
        command_name: str = "twist",
        push_relax: float = 0.5,
        v0: float = 3.2,
        v1: float = 4.2,
        push_relax_start: float = 0.5,
        ramp_steps: int = 1_000_000,
        max_fall_frac: float = 0.10,
    ) -> None:
        del push_relax
        done = getattr(env, "_xt_push_ramp_steps", 0)
        ff = getattr(env, "_xt_speed_fall_frac", float("nan"))
        if not (ff == ff) or ff < max_fall_frac:  # NaN = not measured yet
            done += 1
        env._xt_push_ramp_steps = done
        relax = float(push_relax_start) * max(0.0, 1.0 - done / max(int(ramp_steps), 1))
        env._xt_push_relax = relax
        super().__call__(env, env_ids, force_magnitude, duration_s, cooldown_s, asset_cfg,
                         command_name=command_name, push_relax=relax, v0=v0, v1=v1)


def motor_strength_scale(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    scale_range: tuple[float, float] = (0.9, 1.1),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Per env and joint, scale every DC motor's stall torque AND torque cap by
    ``U(scale_range)`` (the leaderboard proxy's Monte-Carlo worlds do the same:
    +-10 %). The no-load speed and the PD gains are untouched (deploy
    contract). Use with ``mode="reset"``."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    lo, hi = scale_range
    for a in asset.actuators:
        sat = getattr(a, "saturation_effort", None)
        if sat is None or getattr(a, "default_force_limit", None) is None:
            continue
        n = sat.shape[1]
        s = lo + torch.rand(env_ids.numel(), n, device=env.device) * (hi - lo)
        sat[env_ids] = float(a.cfg.saturation_effort) * s
        a.set_effort_limit(env_ids, effort_limit=a.default_force_limit[env_ids] * s)


@requires_model_fields("geom_solref", "geom_friction")
def wheel_contact_softness(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    timeconst_range: tuple[float, float] = (0.02, 0.04),
    rolling_range: tuple[float, float] = (0.005, 0.02),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Ground softness and rolling resistance for grass / turf, set on the WHEEL
    geoms: they carry ``priority="1"``, so their solref and friction are the
    contact's. ``solref[0]`` (time constant, MuJoCo default 0.02 = stiff) ~
    ``U(timeconst_range)``; rolling friction ``friction[2]`` [m] (MJCF 0.01) ~
    ``U(rolling_range)``. Sliding friction is left to ``foot_friction``.
    ``asset_cfg.geom_names``: the wheel collision geoms."""
    from mjlab.envs.mdp.dr._core import _randomize_model_field

    _randomize_model_field(env, env_ids, "geom_solref", entity_type="geom",
                           ranges=timeconst_range, operation="abs", asset_cfg=asset_cfg,
                           axes=[0], default_axes=[0], valid_axes=[0, 1])
    _randomize_model_field(env, env_ids, "geom_friction", entity_type="geom",
                           ranges=rolling_range, operation="abs", asset_cfg=asset_cfg,
                           axes=[2], default_axes=[0], valid_axes=[0, 1, 2])



def _phase_lerp(env: "ManagerBasedRlEnv", a: tuple[float, float], b: tuple[float, float],
                start_step: int, ramp_steps: int) -> tuple[float, float]:
    r = min(max((int(env.common_step_counter) - start_step) / max(ramp_steps, 1), 0.0), 1.0)
    return (a[0] + r * (b[0] - a[0]), a[1] + r * (b[1] - a[1]))


@requires_model_fields("geom_solref", "geom_friction")
def scheduled_wheel_contact_softness(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    timeconst_range: tuple[float, float],
    rolling_range: tuple[float, float],
    timeconst_range_end: tuple[float, float],
    rolling_range_end: tuple[float, float],
    start_step: int,
    ramp_steps: int,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """:func:`wheel_contact_softness` with its ranges moved linearly from the
    start to the ``*_end`` ranges between ``start_step`` and
    ``start_step + ramp_steps`` (env steps): ground randomisation that widens in
    a later phase of the same run instead of slowing the early one."""
    wheel_contact_softness(
        env, env_ids,
        timeconst_range=_phase_lerp(env, timeconst_range, timeconst_range_end, start_step, ramp_steps),
        rolling_range=_phase_lerp(env, rolling_range, rolling_range_end, start_step, ramp_steps),
        asset_cfg=asset_cfg)


def scheduled_motor_strength_scale(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    scale_range: tuple[float, float],
    scale_range_end: tuple[float, float],
    start_step: int,
    ramp_steps: int,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """:func:`motor_strength_scale` with ``scale_range`` moved to
    ``scale_range_end`` over the phase ramp (see
    :func:`scheduled_wheel_contact_softness`)."""
    motor_strength_scale(
        env, env_ids,
        scale_range=_phase_lerp(env, scale_range, scale_range_end, start_step, ramp_steps),
        asset_cfg=asset_cfg)


# --------------------------------------------------------------------------- #
# Sprint9: worst-case payload and motor characterisation                      #
# --------------------------------------------------------------------------- #
# Whole-robot COM of the nominal DHAV-1W at its default stance, in the base
# frame (MuJoCo, ``dhav1w.xml``): x -0.031, y 0, z -0.086 m; total mass 22.914 kg.
DHAV1W_WHOLE_COM_B = (-0.0306, 0.0, -0.0862)
DHAV1W_MASS_KG = 22.914


def payload_target_position(
    shift: torch.Tensor,
    payload_kg: torch.Tensor,
    whole_com_b: tuple[float, float, float] = DHAV1W_WHOLE_COM_B,
    robot_mass_kg: float = DHAV1W_MASS_KG,
    place_lo: tuple[float, float, float] = (-0.30, -0.25, 0.0),
    place_hi: tuple[float, float, float] = (0.30, 0.25, 0.55),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Where to put ``payload_kg`` [N] so the WHOLE robot's COM moves by
    ``shift`` [N, 3] (base frame), and the shift actually obtained.

    New COM = (M c0 + m p) / (M + m) = c0 + shift  =>  p = c0 + shift (M + m) / m.
    ``p - c0`` is clipped to the placement box ``[place_lo, place_hi]`` (a payload
    is bolted on the robot, not 1 m away), so a light payload reaches a
    smaller shift than asked: the returned ``shift`` is the real one.
    """
    c0 = torch.tensor(whole_com_b, device=shift.device, dtype=shift.dtype)
    lo = torch.tensor(place_lo, device=shift.device, dtype=shift.dtype)
    hi = torch.tensor(place_hi, device=shift.device, dtype=shift.dtype)
    m = payload_kg.clamp(min=1e-6).unsqueeze(-1)
    rel = shift * (robot_mass_kg + m) / m
    rel = torch.maximum(torch.minimum(rel, hi), lo)
    p = c0 + rel
    real = m * rel / (robot_mass_kg + m)
    real = torch.where(payload_kg.unsqueeze(-1) > 1e-6, real, torch.zeros_like(real))
    return p, real


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
def payload_whole_body_com(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    mass_range: tuple[float, float] = (0.0, 15.0),
    shift_x: tuple[float, float] = (-0.07, 0.07),
    shift_y: tuple[float, float] = (-0.07, 0.07),
    shift_z: tuple[float, float] = (0.0, 0.14),
    zero_frac: float = 0.15,
    corner_frac: float = 0.3,
    half_size: tuple[float, float, float] = (0.10, 0.08, 0.05),
    severity_start: float = 1.0,
    ramp_steps: int = 0,
    whole_com_b: tuple[float, float, float] = DHAV1W_WHOLE_COM_B,
    robot_mass_kg: float = DHAV1W_MASS_KG,
    place_lo: tuple[float, float, float] = (-0.30, -0.25, 0.0),
    place_hi: tuple[float, float, float] = (0.30, 0.25, 0.55),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
) -> None:
    """A payload box rigidly added to the trunk such that the WHOLE robot's COM
    moves by up to ``shift_*`` (problem statement: "the robot's COM could
    easily vary with at least +-7 cm in x & y and +14 cm in z"), read at its
    worst: the shift is the whole robot's, not the payload's.

    Per env (``mode="reset"``): payload mass ``m ~ U(mass_range)`` (0 for
    ``zero_frac`` of the envs); target shift uniform in the box, or (for
    ``corner_frac`` of the payload envs) at one of its 8 corners; the box
    position follows from :func:`payload_target_position`. The trunk's
    pseudo-inertia matrix becomes ``J_trunk + J_box`` (pseudo-inertia is
    additive in one frame, so mass, COM, inertia and principal axes stay
    exactly consistent). ``severity`` scales the shift box from
    ``severity_start`` to 1 over ``ramp_steps`` env steps.

    Writes ``env._xt_payload_kg`` and ``env._xt_payload_shift`` (real whole-COM
    shift, base frame) for logging and tests.
    """
    from mjlab.envs.mdp.dr._core import _get_entity_indices, _select_default_values
    from mjlab.envs.mdp.dr.body import _decompose_pseudo_inertia_J, _reconstruct_pseudo_inertia_J

    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)
    n = env_ids.numel()
    if n == 0:
        return
    dev = env.device
    entity_indices = _get_entity_indices(asset.indexing, asset_cfg, "body", False)
    assert len(entity_indices) == 1, "payload_whole_body_com: select exactly one body (the trunk)"

    r = 1.0
    if ramp_steps > 0:
        r = min(max(int(env.common_step_counter) / ramp_steps, 0.0), 1.0)
    sev = float(severity_start) + r * (1.0 - float(severity_start))

    lo = torch.tensor([shift_x[0], shift_y[0], shift_z[0]], device=dev) * sev
    hi = torch.tensor([shift_x[1], shift_y[1], shift_z[1]], device=dev) * sev
    u = torch.rand(n, 3, device=dev)
    shift = lo + u * (hi - lo)
    corner = torch.rand(n, device=dev) < float(corner_frac)
    corners = torch.where(torch.rand(n, 3, device=dev) < 0.5, lo, hi)
    shift = torch.where(corner.unsqueeze(-1), corners, shift)
    mass = mass_range[0] + torch.rand(n, device=dev) * (mass_range[1] - mass_range[0])
    mass = torch.where(torch.rand(n, device=dev) < float(zero_frac), torch.zeros_like(mass), mass)
    pos, real = payload_target_position(shift, mass, whole_com_b, robot_mass_kg, place_lo, place_hi)

    def_mass = _select_default_values(env, "body_mass", env_ids, entity_indices)      # [n, 1]
    def_ipos = _select_default_values(env, "body_ipos", env_ids, entity_indices)      # [n, 1, 3]
    def_inertia = _select_default_values(env, "body_inertia", env_ids, entity_indices)
    def_iquat = _select_default_values(env, "body_iquat", env_ids, entity_indices)
    J = _reconstruct_pseudo_inertia_J(def_mass, def_ipos, def_inertia, def_iquat)

    a, b, c = (float(v) for v in half_size)
    box_inertia = torch.tensor([b * b + c * c, a * a + c * c, a * a + b * b], device=dev) / 3.0
    p_mass = mass.unsqueeze(-1)                                                     # [n, 1]
    p_inertia = (p_mass.unsqueeze(-1) * box_inertia).expand(n, 1, 3)
    p_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(n, 1, 4)
    J_box = _reconstruct_pseudo_inertia_J(p_mass, pos.unsqueeze(1), p_inertia, p_quat)
    mass_new, ipos_new, inertia_new, iquat_new = _decompose_pseudo_inertia_J(J + J_box)

    env_grid, entity_grid = torch.meshgrid(env_ids, entity_indices, indexing="ij")
    env.sim.model.body_mass[env_grid, entity_grid] = mass_new
    env.sim.model.body_ipos[env_grid, entity_grid] = ipos_new
    env.sim.model.body_inertia[env_grid, entity_grid] = inertia_new
    env.sim.model.body_iquat[env_grid, entity_grid] = iquat_new

    if getattr(env, "_xt_payload_kg", None) is None:
        env._xt_payload_kg = torch.zeros(env.num_envs, device=dev)
        env._xt_payload_shift = torch.zeros(env.num_envs, 3, device=dev)
    ids = env_ids.long()
    env._xt_payload_kg[ids] = mass
    env._xt_payload_shift[ids] = real


def motor_characterisation_scale(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    torque_range: tuple[float, float] = (0.85, 1.1),
    speed_range: tuple[float, float] = (0.9, 1.1),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Per env and joint, a different DC-motor characterisation than the
    nominal one: stall torque and torque cap x ``U(torque_range)`` (as
    :func:`motor_strength_scale`) AND no-load speed x ``U(speed_range)``. xTerra
    (14 Nov): the final evaluation uses its own torque-speed characterisation,
    "might not be perfect or depicting actual hw, but the policy is expected to
    be robust". PD gains are untouched. Use with ``mode="reset"``."""
    motor_strength_scale(env, env_ids, scale_range=torque_range, asset_cfg=asset_cfg)
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    lo, hi = speed_range
    for a in asset.actuators:
        v = getattr(a, "velocity_limit_motor", None)
        if v is None:
            continue
        s = lo + torch.rand(env_ids.numel(), v.shape[1], device=env.device) * (hi - lo)
        v[env_ids] = float(a.cfg.velocity_limit) * s


# --------------------------------------------------------------------------- #
# Robust7.7: fixed per-env LANES with their own randomisation and severity     #
# --------------------------------------------------------------------------- #
# Every env belongs to one lane for the whole run. Lane 0 is the SPEED lane:
# the Speed6 world, unchanged (the anchor in ``rl/anchor_ppo.py`` keeps the
# policy there close to its warm start). Lanes 1.. are ROBUSTNESS lanes, each
# tied to a case of the hidden-gate stand-in; their randomisation moves from
# the Speed6 range (severity 0) to the stand-in / problem-statement range
# (severity 1) as ``curriculums.robust_lanes`` raises the lane's severity.
_GOLDEN = 0.6180339887498949


def lane_index(env: "ManagerBasedRlEnv", lane_fracs: tuple[float, ...]) -> torch.Tensor:
    """``[num_envs]`` long: the lane of every env, fixed for the run.

    Lane = bucket of ``frac((i + 0.5) * golden ratio)`` in the cumulative
    ``lane_fracs``. The low-discrepancy sequence spreads every lane evenly over
    the env index, and mjlab hands out terrain columns in contiguous index
    blocks, so each lane gets its share of every terrain column. Cached on the
    env as ``_xt_lane`` (the fractions must be the same everywhere)."""
    lane = getattr(env, "_xt_lane", None)
    if lane is not None:
        assert getattr(env, "_xt_lane_fracs", None) == tuple(lane_fracs), "one lane_fracs per env"
        return lane
    fr = torch.tensor([float(f) for f in lane_fracs], dtype=torch.float64)
    assert abs(float(fr.sum()) - 1.0) < 1e-6, f"lane_fracs must sum to 1, got {lane_fracs}"
    u = torch.frac((torch.arange(env.num_envs, dtype=torch.float64) + 0.5) * _GOLDEN)
    edges = torch.cumsum(fr, 0)[:-1]
    lane = torch.bucketize(u, edges, right=True).to(env.device)
    env._xt_lane = lane
    env._xt_lane_fracs = tuple(lane_fracs)
    return lane


def lane_severity(env: "ManagerBasedRlEnv", n_lanes: int) -> torch.Tensor:
    """``[n_lanes]`` float in [0, 1] (``env._xt_lane_sev``, written by
    ``curriculums.robust_lanes``; 0 until it first runs)."""
    sev = getattr(env, "_xt_lane_sev", None)
    if sev is None or sev.numel() != n_lanes:
        sev = torch.zeros(n_lanes, device=env.device)
        env._xt_lane_sev = sev
    return sev


def _lerp_range(base: tuple[float, float], hard: tuple[float, float], s: float) -> tuple[float, float]:
    return (base[0] + s * (hard[0] - base[0]), base[1] + s * (hard[1] - base[1]))


def _lane_groups(env, env_ids, lane_fracs, lanes):
    """Yield ``(lane, severity, ids)`` for the reset ``env_ids`` in each of ``lanes``."""
    lane = lane_index(env, lane_fracs)
    sev = lane_severity(env, len(lane_fracs))
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    for k in lanes:
        ids = env_ids[lane[env_ids] == int(k)]
        if ids.numel() > 0:
            yield int(k), float(sev[int(k)]), ids


def lane_motor_characterisation(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    lane_fracs: tuple[float, ...],
    lanes: tuple[int, ...],
    torque_range: tuple[float, float],
    speed_range: tuple[float, float],
    torque_range_hard: tuple[float, float],
    speed_range_hard: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """:func:`motor_characterisation_scale` on the envs of ``lanes`` with the
    ranges moved toward ``*_hard`` by the lane's severity. ``mode="reset"``,
    placed AFTER the all-env ``motor_strength`` event (it overwrites them)."""
    for _k, s, ids in _lane_groups(env, env_ids, lane_fracs, lanes):
        motor_characterisation_scale(env, ids, torque_range=_lerp_range(torque_range, torque_range_hard, s),
                                     speed_range=_lerp_range(speed_range, speed_range_hard, s),
                                     asset_cfg=asset_cfg)


def lane_ground_contact(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    lane_fracs: tuple[float, ...],
    lanes: tuple[int, ...],
    friction_range: tuple[float, float],
    friction_range_hard: tuple[float, float],
    timeconst_range: tuple[float, float],
    timeconst_range_hard: tuple[float, float],
    rolling_range: tuple[float, float],
    rolling_range_hard: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Wheel sliding friction (axis 0), ground softness and rolling resistance
    for the envs of ``lanes``, each range moved toward its ``*_hard`` end by the
    lane's severity (grass: mu 0.4-0.6, rolling 0.015-0.025 m, soft).
    ``asset_cfg.geom_names``: the wheel collision geoms (they carry the
    contact's friction and solref, ``priority=1``). ``mode="reset"``, after the
    all-env ``foot_friction`` / ``wheel_contact_softness`` events."""
    from mjlab.envs.mdp.dr import geom_friction

    for _k, s, ids in _lane_groups(env, env_ids, lane_fracs, lanes):
        geom_friction(env, ids, ranges=_lerp_range(friction_range, friction_range_hard, s),
                      asset_cfg=asset_cfg, operation="abs", axes=[0], shared_random=True)
        wheel_contact_softness(env, ids, timeconst_range=_lerp_range(timeconst_range, timeconst_range_hard, s),
                               rolling_range=_lerp_range(rolling_range, rolling_range_hard, s),
                               asset_cfg=asset_cfg)


def lane_payload(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    lane_fracs: tuple[float, ...],
    lanes: tuple[int, ...],
    mass_range: tuple[float, float],
    mass_range_hard: tuple[float, float],
    com_scale: float,
    com_scale_hard: float,
    corner_frac: float,
    corner_frac_hard: float,
    zero_frac: float,
    zero_frac_hard: float,
    shift_x: tuple[float, float] = (-0.07, 0.07),
    shift_y: tuple[float, float] = (-0.07, 0.07),
    shift_z: tuple[float, float] = (0.0, 0.14),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
) -> None:
    """:func:`payload_whole_body_com` on the envs of ``lanes``: mass range, the
    share of the full whole-robot COM box (``shift_*`` x ``com_scale``), corner
    and zero shares all moved toward ``*_hard`` by the lane's severity.
    ``mode="reset"``, after the all-env ``payload`` event."""
    for _k, s, ids in _lane_groups(env, env_ids, lane_fracs, lanes):
        c = com_scale + s * (com_scale_hard - com_scale)
        payload_whole_body_com(
            env, ids, mass_range=_lerp_range(mass_range, mass_range_hard, s),
            shift_x=(c * shift_x[0], c * shift_x[1]), shift_y=(c * shift_y[0], c * shift_y[1]),
            shift_z=(c * shift_z[0], c * shift_z[1]),
            zero_frac=zero_frac + s * (zero_frac_hard - zero_frac),
            corner_frac=corner_frac + s * (corner_frac_hard - corner_frac), asset_cfg=asset_cfg)


def _per_env_lerp(env, lane_fracs, lanes, base: tuple[float, float], hard: tuple[float, float]):
    """``([N] lo, [N] hi)``: ``base`` everywhere, moved toward ``hard`` by the
    lane severity on the envs of ``lanes``."""
    lane = lane_index(env, lane_fracs)
    sev = lane_severity(env, len(lane_fracs))
    s = torch.zeros(env.num_envs, device=env.device)
    for k in lanes:
        s = torch.where(lane == int(k), sev[int(k)].expand_as(s), s)
    lo = base[0] + s * (hard[0] - base[0])
    hi = base[1] + s * (hard[1] - base[1])
    return lo, hi


class lane_push_impulse(horizontal_push_impulse):
    """:class:`horizontal_push_impulse` whose force band depends on the lane:
    ``force_magnitude`` everywhere, moved toward ``force_magnitude_hard`` on
    the envs of ``lanes`` by the lane's severity (stand-in: 250 N x 0.1 s at
    any speed and gait phase). Use with ``mode="step"`` in place of the
    all-env push event."""

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        force_magnitude: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
        lane_fracs: tuple[float, ...] = (1.0,),
        lanes: tuple[int, ...] = (),
        force_magnitude_hard: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        del env_ids, asset_cfg, cooldown_s  # cooldown is captured at init
        dt = self._step_dt
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._sample_cooldown(len(ids))

        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        lo, hi = _per_env_lerp(env, lane_fracs, lanes, force_magnitude, force_magnitude_hard)
        mag = lo[ids] + torch.rand(n, device=self._device) * (hi[ids] - lo[ids])
        heading = torch.rand(n, device=self._device) * (2.0 * torch.pi)
        forces = torch.zeros((n, self._num_bodies, 3), device=self._device)
        forces[:, :, 0] = (mag * torch.cos(heading)).unsqueeze(1)
        forces[:, :, 1] = (mag * torch.sin(heading)).unsqueeze(1)
        torques = torch.zeros_like(forces)
        self._asset.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=self._body_ids)
        d_lo, d_hi = duration_s
        self._time_remaining[ids] = d_lo + torch.rand(n, device=self._device) * (d_hi - d_lo)
        self._active[ids] = True
        self._interval_time_left[ids] = self._sample_cooldown(n)


class lane_yaw_moment(constant_yaw_moment):
    """:class:`constant_yaw_moment` whose range depends on the lane (the
    payload lane: a 7 cm lateral COM loads one side ~2:1 and its rolling drag
    turns the robot with ~2-3 N.m). Use with ``mode="step"`` after the push."""

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        torque_range: tuple[float, float],
        zero_frac: float,
        asset_cfg: SceneEntityCfg,
        lane_fracs: tuple[float, ...] = (1.0,),
        lanes: tuple[int, ...] = (),
        torque_range_hard: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        del env_ids, asset_cfg
        fresh = env.episode_length_buf <= 1
        if fresh.any():
            lo, hi = _per_env_lerp(env, lane_fracs, lanes, torque_range, torque_range_hard)
            n = int(fresh.sum())
            u = torch.rand(n, device=self._tz.device)
            tz = lo[fresh] + u * (hi[fresh] - lo[fresh])
            tz *= (torch.rand(n, device=self._tz.device) >= zero_frac).float()
            self._tz[fresh] = tz
        torques = torch.zeros((env.num_envs, self._num_bodies, 3), device=self._tz.device)
        torques[:, :, 2] = self._tz.unsqueeze(1)
        self._asset.write_external_wrench_to_sim(None, torques, body_ids=self._body_ids)  # type: ignore[arg-type]


def lane_actuator_latency(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    lane_fracs: tuple[float, ...],
    lanes: tuple[int, ...],
    max_lag: int,
    max_lag_hard: int,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Per-lane actuator latency. ``mode="startup"``.

    mjlab draws every env's lag from one ``[min_lag, max_lag]`` (the actuator
    cfg's ``delay_max_lag``, which must be >= ``max_lag_hard`` so the buffer
    can hold it). This replaces the lag draw of every actuator delay buffer
    with ``floor(U * (cap + 1))``, ``cap`` = ``max_lag`` physics steps outside
    ``lanes`` (the same uniform 0..max_lag draw as before) and
    ``round(max_lag + severity * (max_lag_hard - max_lag))`` inside them, read
    at every draw, so the cap follows the lane severity during the run.
    Hold period and per-env phase are kept."""
    del env_ids
    asset = env.scene[asset_cfg.name]
    buffers = []
    for a in asset.actuators:
        buf = getattr(a, "_delay_buffer", None)
        if buf is not None and all(buf is not b for b in buffers):
            buffers.append(buf)
    if not buffers:
        return
    for buf in buffers:
        assert buf.max_lag >= int(max_lag_hard), (
            f"actuator delay_max_lag {buf.max_lag} < max_lag_hard {max_lag_hard}")

    def cap() -> torch.Tensor:
        lo, _hi = _per_env_lerp(env, lane_fracs, lanes, (float(max_lag), 0.0), (float(max_lag_hard), 0.0))
        return torch.round(lo).long()

    for buf in buffers:
        def _sample(mask: torch.Tensor, _buf=buf) -> torch.Tensor:
            c = cap().to(_buf.device)
            u = torch.rand(_buf.batch_size, device=_buf.device, generator=_buf.generator)
            lags = torch.floor(u * (c + 1).float()).long().clamp(min=_buf.min_lag)
            return torch.minimum(lags, c.clamp(min=_buf.min_lag))
        buf._sample_lags = _sample
    env._xt_latency_cap = cap


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
def payload_per_env_table(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    table: tuple[tuple[float, float, float, float], ...],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
) -> None:
    """Evaluation payload: env ``i`` carries ``table[i % len(table)]`` =
    ``(mass_kg, shift_x, shift_y, shift_z)``, the WHOLE robot's COM shift in
    the base frame, placed exactly (no sampling) by
    :func:`payload_whole_body_com`. ``mode="reset"``. Used by
    ``scripts/mjlab/payload_steer_test.py`` to give each env a fixed case."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device).long()
    rows = env_ids % len(table)
    for r in torch.unique(rows).tolist():
        m, sx, sy, sz = (float(v) for v in table[r])
        payload_whole_body_com(
            env, env_ids[rows == r], mass_range=(m, m), shift_x=(sx, sx), shift_y=(sy, sy), shift_z=(sz, sz),
            zero_frac=0.0, corner_frac=0.0, asset_cfg=asset_cfg,
        )
