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

import os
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


# ===================== plan 39 W1: the 33-35 rad/s wheel plant =====================
# The organisers (3 Dec) set the wheel's ACTUAL top speed to 33-35 rad/s, down from 40. The constants derive the free
# spin W from T (1 - W / V) = F + b W (T saturation torque, V no-load speed, F friction loss, b viscous damping); the
# same W can come from more damping (the team's constants change, "D") or a weaker motor ("N"). The policy cannot tell
# the two apart from its observations, so each robot draws W and a split q between them:
#     b_D = (T (1 - W / V0) - F) / W,   b = b0 + q (b_D - b0),   V = W / (1 - (F + b W) / T)
# q = 1 is all damping (V = V0), q = 0 all motor (b = b0). The W band ramps from w_start to w_end over ramp_iters
# training iterations (counted from this run's first reset), then holds. hedge_frac of the robots keep W in hedge_range.


@requires_model_fields("dof_damping", "dof_frictionloss")
def wheel_plant(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    w_start: tuple[float, float] = (40.0, 40.0),
    w_end: tuple[float, float] = (33.0, 35.0),
    ramp_iters: int = 450,
    steps_per_iter: int = 48,
    hedge_frac: float = 0.15,
    hedge_range: tuple[float, float] = (35.0, 40.0),
    d_frac: float = 0.3,
    n_frac: float = 0.3,
    mixed_q: tuple[float, float] = (0.2, 0.8),
    friction_range: tuple[float, float] = (0.2, 0.2),
    torque: float = 14.0,
    v0: float = 45.0,
    b0: float = 0.03388889,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_wheel_joint",)),
) -> None:
    """Draw a per-robot wheel plant (damping, friction loss, motor no-load speed) with free spin in the ramped band."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return
    dev = env.device

    # ramp clock from this run's start. A full resume restores the step counter AFTER the startup reset, so the clock
    # re-anchors whenever the counter jumps by more than ten iterations between two calls (resets come every episode).
    now = int(env.common_step_counter)
    st = env.__dict__.setdefault("_xt_wheel_plant_clock", {"step0": now, "last": now})
    if abs(now - st["last"]) > 10 * steps_per_iter:
        st["step0"] = now
    st["last"] = now
    step0 = st["step0"]
    # XT_W33_RAMP_DONE: ramp iterations already done before a resume (the clock re-anchors on resume).
    done = int(os.environ.get("XT_W33_RAMP_DONE", "0")) * steps_per_iter
    a = min(1.0, float(env.common_step_counter - step0 + done) / max(1, steps_per_iter * ramp_iters))
    lo = w_start[0] + a * (w_end[0] - w_start[0])
    hi = w_start[1] + a * (w_end[1] - w_start[1])
    w = lo + (hi - lo) * torch.rand(n, device=dev)
    if hedge_frac > 0 and a > 0:
        hedge = torch.rand(n, device=dev) < hedge_frac
        hl = max(hi, hedge_range[0]); hh = max(hl, hedge_range[1])
        w = torch.where(hedge, hl + (hh - hl) * torch.rand(n, device=dev), w)

    u = torch.rand(n, device=dev)
    q = mixed_q[0] + (mixed_q[1] - mixed_q[0]) * torch.rand(n, device=dev)
    q = torch.where(u < d_frac, torch.ones_like(q), torch.where(u < d_frac + n_frac, torch.zeros_like(q), q))
    f = friction_range[0] + (friction_range[1] - friction_range[0]) * torch.rand(n, device=dev)

    b_d = (torque * (1.0 - w / v0) - f) / w
    b = b0 + q * (b_d - b0)
    v = w / (1.0 - (f + b * w) / torque)

    # passive joint terms on the wheel dofs (all four wheels share the robot's draw)
    dof = asset.indexing.joint_v_adr[asset_cfg.joint_ids].to(device=dev, dtype=torch.long)
    eg, dg = torch.meshgrid(env_ids, dof, indexing="ij")
    env.sim.model.dof_damping[eg, dg] = b.unsqueeze(1).expand(-1, dof.numel())
    env.sim.model.dof_frictionloss[eg, dg] = f.unsqueeze(1).expand(-1, dof.numel())

    # motor no-load speed of the wheel DC motors (in place: fused actuator params are views)
    for act in asset.actuators:
        vl = getattr(act, "velocity_limit_motor", None)
        if vl is None or not all("wheel" in t for t in act.target_names):
            continue
        vl[env_ids, :] = v.unsqueeze(1).expand(-1, vl.shape[1])

    ww = env.__dict__.get("_xt_wheel_w")                 # per-robot free spin, read by label masks (training only)
    if ww is None:
        ww = env.__dict__["_xt_wheel_w"] = torch.full((env.num_envs,), w_start[1], device=dev)
    ww[env_ids] = w
    log = env.extras.setdefault("log", {})
    log["Plant/wheel_w_lo"] = lo
    log["Plant/wheel_w_hi"] = hi
    log["Plant/wheel_damping_mean"] = float(b.mean())
    log["Plant/wheel_noload_mean"] = float(v.mean())


# Plan 41 (5 Dec 2026, Claude + Codex): per-robot leg PD gain spread, supply sag and leg torque derating, drawn at reset
# AFTER leg_motor_law (which, with exact_frac 1, restores every leg motor to nominal) and wheel_plant (which writes the
# wheel no-load speed for this reset). Every value is written from a nominal / freshly written base, so scales never
# compound across resets. Training only: deploy gains are unchanged.
#   share `frac` of the robots is randomised (flag env._xt_dr_flag); the rest are nominal reference robots;
#   kp, kd: one multiplier per robot, times a per-joint spread U(1 - joint_spread, 1 + joint_spread);
#   sag (shares of ALL robots, drawn inside the randomised group): the speed axis of every motor (leg
#   velocity_limit_motor, so the measured curve and the knee's zero-torque speed shrink; wheel no-load speed, so the
#   free spin drops below the plant's W at the plant's damping); torque: leg saturation_effort (scales the measured law).
def leg_motor_dr(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    frac: float = 0.7,
    kp_range: tuple[float, float] = (0.75, 1.2),
    kd_range: tuple[float, float] = (0.7, 1.3),
    joint_spread: float = 0.05,
    sag_frac: float = 0.5,
    sag_range: tuple[float, float] = (0.85, 0.95),
    tq_frac: float = 0.25,
    tq_range: tuple[float, float] = (0.8, 1.0),
    sag_tq_couple: float = 0.0,
    deep_sag_frac: float = 0.0,
    deep_sag_range: tuple[float, float] = (0.7, 0.8),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """sag_tq_couple c > 0 (plan 42): one supply draw lowers both axes, the leg torque factor is at most 1 - c (1 - sag)
    on every sagged robot (on top of the independent torque draw)."""
    from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator

    asset = env.scene[asset_cfg.name]
    n_all, dev = env.num_envs, env.device
    if env_ids is None:
        env_ids = torch.arange(n_all, device=dev)
    ids = env_ids.to(dev, dtype=torch.long)
    n = ids.numel()
    if n == 0:
        return
    for name, v in (("_xt_dr_flag", False), ("_xt_dr_sag", 1.0), ("_xt_dr_kp", 1.0), ("_xt_dr_kd", 1.0),
                    ("_xt_dr_tq", 1.0)):
        if name not in env.__dict__:
            env.__dict__[name] = (torch.zeros(n_all, dtype=torch.bool, device=dev) if isinstance(v, bool)
                                  else torch.full((n_all,), v, device=dev))

    def u(lo_hi, k):
        return lo_hi[0] + torch.rand(k, device=dev) * (lo_hi[1] - lo_hi[0])

    dr = torch.rand(n, device=dev) < frac
    one = torch.ones(n, device=dev)
    kp = torch.where(dr, u(kp_range, n), one)
    kd = torch.where(dr, u(kd_range, n), one)
    p_sag = min(1.0, sag_frac / max(frac, 1e-6))
    p_tq = min(1.0, tq_frac / max(frac, 1e-6))
    r_sag = torch.rand(n, device=dev)
    sag = torch.where(dr & (r_sag < p_sag), u(sag_range, n), one)
    if deep_sag_frac > 0.0:   # plan 43: a deep-sag cohort, disjoint from the moderate one (share of ALL robots)
        p_deep = min(1.0 - p_sag, deep_sag_frac / max(frac, 1e-6))
        sag = torch.where(dr & (r_sag >= p_sag) & (r_sag < p_sag + p_deep), u(deep_sag_range, n), sag)
    tq = torch.where(dr & (torch.rand(n, device=dev) < p_tq), u(tq_range, n), one)
    if sag_tq_couple > 0.0:
        tq = torch.minimum(tq, 1.0 - sag_tq_couple * (1.0 - sag))
    env._xt_dr_flag[ids] = dr
    env._xt_dr_sag[ids], env._xt_dr_kp[ids], env._xt_dr_kd[ids], env._xt_dr_tq[ids] = sag, kp, kd, tq

    n_leg, n_wheel = 0, 0
    for a in asset.actuators:
        if isinstance(a, MeasuredLegActuator):
            nj = a.stiffness.shape[1]
            sp_p = torch.where(dr[:, None], 1.0 + (torch.rand(n, nj, device=dev) * 2 - 1) * joint_spread,
                               torch.ones(n, nj, device=dev))
            sp_d = torch.where(dr[:, None], 1.0 + (torch.rand(n, nj, device=dev) * 2 - 1) * joint_spread,
                               torch.ones(n, nj, device=dev))
            a.stiffness[ids] = a.default_stiffness[ids] * kp[:, None] * sp_p
            a.damping[ids] = a.default_damping[ids] * kd[:, None] * sp_d
            a.saturation_effort[ids] = a.sat_nominal[ids] * tq[:, None]
            a.velocity_limit_motor[ids] = a.vel_nominal[ids] * sag[:, None]
            n_leg += nj
        else:
            vl = getattr(a, "velocity_limit_motor", None)
            if vl is not None and all("wheel" in t for t in a.target_names):
                vl[ids] = vl[ids] * sag[:, None]       # wheel_plant wrote it this reset (absolute), so no compounding
                n_wheel += vl.shape[1]
    if not env.__dict__.get("_xt_dr_said"):
        env._xt_dr_said = True
        print(f"[INFO] leg_motor_dr: {n_leg} leg joints, {n_wheel} wheel joints; frac {frac}, kp {kp_range}, kd {kd_range}, "
              f"spread {joint_spread}, sag {sag_frac} x {sag_range}, torque {tq_frac} x {tq_range}, sag-torque couple "
              f"{sag_tq_couple}", flush=True)
    assert n_leg == 12 and n_wheel == 4, ("leg_motor_dr: expected 12 leg and 4 wheel joints", n_leg, n_wheel)
    log = env.extras.setdefault("log", {})
    f = env._xt_dr_flag
    log["DR/frac"] = float(f.float().mean())
    log["DR/kp_mean_dr"] = float(env._xt_dr_kp[f].mean()) if bool(f.any()) else 1.0
    log["DR/sag_share"] = float((env._xt_dr_sag < 0.999).float().mean())
    log["DR/tq_share"] = float((env._xt_dr_tq < 0.999).float().mean())


# Plan 43 (5 Dec 2026): football-field rolling resistance. A share `frac` of the reset robots get the wheels' rolling
# friction (geom friction axis 2, condim 6; the wheel geoms have contact priority, so their value is the contact's)
# drawn from `rolling_range`, the same for the four wheels; the rest get `nominal` (the MJCF 0.01).
def wheel_rolling_dr(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    frac: float = 0.5,
    rolling_range: tuple[float, float] = (0.01, 0.025),
    nominal: float = 0.01,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", geom_names=(".*_wheel_collision",)),
) -> None:
    from mjlab.envs.mdp.dr import geom_friction

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids.to(env.device, dtype=torch.long)
    if ids.numel() == 0:
        return
    pick = torch.rand(ids.numel(), device=env.device) < frac
    on, off = ids[pick], ids[~pick]
    if on.numel():
        geom_friction(env, on, ranges=rolling_range, asset_cfg=asset_cfg, axes=[2], shared_random=True, operation="abs")
    if off.numel():
        geom_friction(env, off, ranges=(nominal, nominal), asset_cfg=asset_cfg, axes=[2], shared_random=True,
                      operation="abs")
    log = env.extras.setdefault("log", {})
    log["R43/rolling_share"] = float(pick.float().mean())
