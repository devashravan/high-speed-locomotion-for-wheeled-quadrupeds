"""xTerra-specific domain-randomization event wrappers.

mjlab's stock ``pseudo_inertia`` event draws every selected env from a single
range -- it cannot express a MIXTURE (most envs carrying a randomized payload, a
fixed fraction carrying none at all). This module adds that mixture on top of
``pseudo_inertia`` by splitting ``env_ids`` into two disjoint subsets and calling
the stock function once per subset. It also adds :class:`foot_impulse`, a
transient per-foot force disturbance.

Domain-randomisation magnitudes here are NOT scheduled on the training
iteration: every band applies in full from step 0.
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
    corner_frac: float = 0.0,
    corner_alpha_range: tuple[float, float] = (0.0, 0.0),
    corner_txy_range: tuple[float, float] = (0.0, 0.0),
    corner_t3_range: tuple[float, float] = (0.0, 0.0),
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

    ``corner_frac`` (default 0): that share of the payload envs is drawn near the corners of the
    problem statement's envelope instead of the full box -- mass from ``corner_alpha_range``,
    COM shift ``|t1|, |t2|`` from ``corner_txy_range`` with a sign per corner (the four corners
    get a quarter each) and ``t3`` from ``corner_t3_range``. Independent uniform draws over the
    box put a heavy payload far off-centre in a few percent of envs only.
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
    n_corner = round(payload_ids.numel() * float(corner_frac))
    if n_corner > 0:
        corner_ids, payload_ids = payload_ids[:n_corner], payload_ids[n_corner:]
        lo, hi = (float(v) for v in corner_txy_range)
        for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            ids = corner_ids[k::4]
            if ids.numel() == 0:
                continue
            pseudo_inertia(
                env,
                ids,
                alpha_range=corner_alpha_range,
                t1_range=tuple(sorted((sx * lo, sx * hi))),
                t2_range=tuple(sorted((sy * lo, sy * hi))),
                t3_range=corner_t3_range,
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
        lateral_frac: float = 0.0,
        exclude_attr: str | None = None,
    ) -> None:
        """``lateral_frac`` (Run 3): share of pushes aimed straight at the robot's side (+-90 deg
        from its heading, either side), as the course's push section does; the rest keep a
        uniformly random heading. ``exclude_attr`` (Stab5 sprint rehearsal): envs flagged True in
        ``env.<exclude_attr>`` are never pushed."""
        excl = getattr(env, exclude_attr, None) if exclude_attr else None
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
        if excl is not None:
            eligible = eligible & ~excl.to(eligible.device)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        lo, hi = force_magnitude
        mag = lo + torch.rand(n, device=self._device) * (hi - lo)
        heading = torch.rand(n, device=self._device) * (2.0 * torch.pi)
        if lateral_frac > 0.0:
            side = torch.where(torch.rand(n, device=self._device) < 0.5, 0.5, -0.5) * torch.pi
            yaw = self._asset.data.heading_w[ids].to(heading.dtype)
            lat = torch.rand(n, device=self._device) < lateral_frac
            heading = torch.where(lat, yaw + side, heading)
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
        exclude_attr: str | None = None,
    ) -> None:
        """``exclude_attr`` (Stab6 sprint rehearsal, round 32): envs flagged in ``env.<exclude_attr>`` get 0 N.m."""
        del env_ids, asset_cfg
        fresh = env.episode_length_buf <= 1
        if fresh.any():
            n = int(fresh.sum())
            lo, hi = torque_range
            tz = lo + torch.rand(n, device=self._tz.device) * (hi - lo)
            tz *= (torch.rand(n, device=self._tz.device) >= zero_frac).float()
            self._tz[fresh] = tz
        torques = torch.zeros((env.num_envs, self._num_bodies, 3), device=self._tz.device)
        tz_all = self._tz
        excl = getattr(env, exclude_attr, None) if exclude_attr else None
        if excl is not None:
            tz_all = torch.where(excl.to(tz_all.device), torch.zeros_like(tz_all), tz_all)
        torques[:, :, 2] = tz_all.unsqueeze(1)
        # forces=None: leave the push force alone, rewrite the torque only.
        self._asset.write_external_wrench_to_sim(None, torques, body_ids=self._body_ids)  # type: ignore[arg-type]


def wheel_joint_damping(
    w_max: torch.Tensor | float,
    saturation_effort: float = 14.0,
    no_load_speed: float = 45.0,
    frictionloss: float = 0.2,
) -> torch.Tensor | float:
    """Wheel joint viscous damping that puts the free-spin balance at ``w_max`` rad/s:
    sat * (1 - W / v_nl) = frictionloss + damping * W (same law as WHEEL_JOINT_DAMPING
    in dhav1w_constants.py: 0.0339 at 40, 0.0832 at 35, 0.0948 at 34, 0.1071 at 33)."""
    return (saturation_effort * (1.0 - w_max / no_load_speed) - frictionloss) / w_max


@requires_model_fields("dof_damping")
def wheel_max_speed(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    w_range: tuple[float, float] = (31.0, 36.0),
    w_start: float = 40.0,
    ramp_steps: int = 0,
    core_range: tuple[float, float] | None = None,
    core_frac: float = 0.0,
    frac: float = 1.0,
    saturation_effort: float = 14.0,
    no_load_speed: float = 45.0,
    frictionloss: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_wheel_joint",)),
) -> None:
    """Reset event: a top wheel speed W per env (rad/s), set through the wheel joint damping.

    The wheel motor (14 N.m, 45 rad/s no-load line), the action clip and deploy.yaml stay as they are; only
    the passive loss changes, so a free wheel settles at W and a loaded one below it, as on the organiser's
    4 Dec wheel. W (all four wheels the same) holds until the next draw and is stored in ``env._xt_wheel_max``.

    Schedule: each env draws a final W_f ~ U(w_range) and gets W = w_start + s * (W_f - w_start), with
    s = env steps / ramp_steps clamped to [0, 1] (``env.common_step_counter``; ramp_steps 0 = full range at
    once). Starting at w_start (the parent's 40) lets the fleet lose the top speed gradually.

    ``core_range`` / ``core_frac``: that share of the draws comes from the narrower core band (the nominal wheel)
    instead of ``w_range`` (the tails a real wheel may drift into). ``frac`` < 1: only that random share of
    ``env_ids`` is redrawn (for a ``mode="interval"`` term that changes W in the middle of some episodes).
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    if not hasattr(env, "_xt_wheel_max"):
        env._xt_wheel_max = torch.full((env.num_envs,), float(w_start), device=env.device)
    if frac < 1.0:
        env_ids = env_ids[torch.rand(env_ids.numel(), device=env.device) < frac]
    k = int(env_ids.numel())
    if k == 0:
        return
    s = 1.0 if ramp_steps <= 0 else min(max(float(env.common_step_counter) / float(ramp_steps), 0.0), 1.0)
    lo, hi = w_range
    w_f = lo + (hi - lo) * torch.rand(k, device=env.device)
    if core_range is not None and core_frac > 0.0:
        clo, chi = core_range
        w_c = clo + (chi - clo) * torch.rand(k, device=env.device)
        w_f = torch.where(torch.rand(k, device=env.device) < core_frac, w_c, w_f)
    w = w_start + s * (w_f - w_start)
    env._xt_wheel_max[env_ids.long()] = w
    asset = env.scene[asset_cfg.name]
    dof = asset.indexing.joint_v_adr[asset_cfg.joint_ids]
    d = wheel_joint_damping(w, saturation_effort, no_load_speed, frictionloss)
    env_grid, dof_grid = torch.meshgrid(env_ids.int(), dof, indexing="ij")
    env.sim.model.dof_damping[env_grid, dof_grid] = d.unsqueeze(1).expand(-1, dof.numel()).to(
        env.sim.model.dof_damping.dtype)
