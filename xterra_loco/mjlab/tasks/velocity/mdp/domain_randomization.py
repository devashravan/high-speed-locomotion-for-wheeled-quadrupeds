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

import math
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.envs.mdp.dr import Distribution, pseudo_inertia
from mjlab.envs.mdp.dr._core import _get_entity_indices, _select_default_values
from mjlab.envs.mdp.dr.body import _decompose_pseudo_inertia_J, _reconstruct_pseudo_inertia_J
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

    ``time_since_push`` [num_envs]: seconds since this env's last push ended,
    0 while one is acting (large before the first); read through
    :func:`time_since_push` by the push-recovery reward and the speed exam.
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self._env = env
        self.time_since_push = torch.full((env.num_envs,), 1.0e3, device=env.device)

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        force_magnitude: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
        lateral_frac: float = 0.0,
        lateral_half_angle: float = math.pi / 6.0,
        level_scale: bool = False,
        exempt_speed_exam: bool = False,
        exempt_sprint_terrains: tuple[str, ...] = (),
        command_name: str = "twist",
        stack: bool = False,
        stack_cooldown_cut: float = 0.6,
    ) -> None:
        """``stack=True``: in a stack episode of intensity ``s`` (:func:`stack_intensity`) the push draws its
        full ranges whatever the row, and each cooldown is shortened by ``stack_cooldown_cut x min(s, 1)``
        (5-10 s -> 2-4 s at ``s`` = 1). Off (default) = the draws below, unchanged.

        ``lateral_frac`` of the pushes are aimed within ``lateral_half_angle``
        [rad] of the body's left or right (50/50); the rest keep a uniform
        heading. 0 (default) = every heading uniform.

        ``level_scale=True``: the upper ends of ``force_magnitude`` and
        ``duration_s`` grow with the env's terrain row (:func:`terrain_difficulty`):
        row 0 pushes with the lower ends, the last row draws the full ranges.

        ``exempt_speed_exam=True`` (with ``level_scale``): envs in the speed
        exam's group (:func:`speed_exam_env_mask`) push as row 0 whatever their
        row, so the exam scores tracking under the base pushes only.

        ``exempt_sprint_terrains`` (with ``level_scale``): envs in the sprint
        lane of ``command_name`` (``is_sprint_env``) standing on one of these
        sub-terrain columns also push as row 0. The flag is read when the push
        is drawn, so it is the current command segment's."""
        del env, env_ids, asset_cfg, cooldown_s  # cooldown is captured at init
        dt = self._step_dt
        # Before the timers move: a push acting during the step just simulated
        # reads 0, its first step after expiry reads dt.
        self.time_since_push = torch.where(
            self._active, torch.zeros_like(self.time_since_push), self.time_since_push + dt
        )
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._stack_cooldown(ids, stack, stack_cooldown_cut)

        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        span = terrain_difficulty(self._env, ids) if level_scale else torch.ones(n, device=self._device)
        if level_scale and exempt_speed_exam:
            span = torch.where(speed_exam_env_mask(self._env, ids), torch.zeros_like(span), span)
        if level_scale and exempt_sprint_terrains:
            sprint = sprint_env_mask(self._env, ids, command_name, exempt_sprint_terrains)
            span = torch.where(sprint, torch.zeros_like(span), span)
        if stack:
            span = torch.where(stack_intensity(self._env, ids) > 0.0, torch.ones_like(span), span)
        lo, hi = force_magnitude
        mag = lo + torch.rand(n, device=self._device) * (hi - lo) * span
        heading = torch.rand(n, device=self._device) * (2.0 * torch.pi)
        if lateral_frac > 0.0:
            heading = torch.where(
                torch.rand(n, device=self._device) < float(lateral_frac),
                lateral_push_heading(
                    self._asset.data.heading_w[ids], torch.rand(n, device=self._device),
                    torch.rand(n, device=self._device), float(lateral_half_angle),
                ),
                heading,
            )
        forces = torch.zeros((n, self._num_bodies, 3), device=self._device)
        forces[:, :, 0] = (mag * torch.cos(heading)).unsqueeze(1)
        forces[:, :, 1] = (mag * torch.sin(heading)).unsqueeze(1)
        torques = torch.zeros_like(forces)
        self._asset.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=self._body_ids)
        d_lo, d_hi = duration_s
        self._time_remaining[ids] = d_lo + torch.rand(n, device=self._device) * (d_hi - d_lo) * span
        self._active[ids] = True
        self._interval_time_left[ids] = self._stack_cooldown(ids, stack, stack_cooldown_cut)
        self.time_since_push[ids] = 0.0  # the rewards after the next physics step see it

    def _stack_cooldown(self, ids: torch.Tensor, stack: bool, cut: float) -> torch.Tensor:
        """Next cooldown of ``ids``: the configured draw, shortened in stack episodes (``stack``)."""
        cool = self._sample_cooldown(len(ids))
        if stack:
            s = stack_intensity(self._env, ids).clamp(max=1.0)
            cool = cool * (1.0 - float(cut) * s)
        return cool


def time_since_push(env: "ManagerBasedRlEnv", event_name: str = "push_force") -> torch.Tensor | None:
    """``[num_envs]`` seconds since each env's last :class:`horizontal_push_impulse`
    ended (0 while one acts); None when ``event_name`` is not such a term."""
    try:
        func = env.event_manager.get_term_cfg(event_name).func
    except (KeyError, ValueError, AttributeError):
        return None
    return getattr(func, "time_since_push", None)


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


def lateral_push_heading(
    yaw: torch.Tensor, u_side: torch.Tensor, u_angle: torch.Tensor, half_angle: float
) -> torch.Tensor:
    """World heading [rad] of a push aimed at the body's left (``u_side < 0.5``)
    or right side, spread uniformly over ``+-half_angle`` around it. ``u_*`` are
    uniform [0, 1) draws, so the kernel is deterministic for tests."""
    side = torch.where(u_side < 0.5, 0.5 * math.pi, -0.5 * math.pi)
    return yaw + side + (2.0 * u_angle - 1.0) * float(half_angle)


# --------------------------------------------------------------------------- payload
def payload_position_for_com_shift(
    c0: torch.Tensor, m0: float, m_p: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    """Payload COM ``p`` [n, 3] (frame of ``c0``) that moves the WHOLE robot's
    COM by ``delta`` [n, 3]: ``(m0 c0 + m_p p) / (m0 + m_p) = c0 + delta`` gives
    ``p = c0 + delta (m0 + m_p) / m_p``. ``m_p`` [n] must be > 0."""
    return c0 + delta * ((m0 + m_p) / m_p).unsqueeze(-1)


def add_box_payload(
    mass: torch.Tensor,
    ipos: torch.Tensor,
    inertia: torch.Tensor,
    iquat: torch.Tensor,
    m_p: torch.Tensor,
    p: torch.Tensor,
    half_size: tuple[float, float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A body's MuJoCo inertial fields after rigidly adding a solid box of mass
    ``m_p`` [n] centred at ``p`` [n, 3] (body frame, axes aligned with it).

    Pseudo-inertia matrices add (Wensing et al., IEEE RA-L 2018): ``J = [[S, h],
    [h^T, m]]`` with ``S = int x x^T dm``, ``h = m c``. A box adds ``S = m_p (p
    p^T + diag(a^2) / 3)`` (``a`` = half sides), ``h = m_p p``. The sum is split
    back into mass, COM, principal moments and frame by mjlab's exact
    eigendecomposition (the same path as ``pseudo_inertia``). ``m_p = 0`` gives
    the inputs back up to round-off."""
    J = _reconstruct_pseudo_inertia_J(mass, ipos, inertia, iquat)
    a2 = torch.tensor([float(h) ** 2 for h in half_size], dtype=J.dtype, device=J.device)
    m = m_p.to(J.dtype)
    p = p.to(J.dtype)
    S = m[:, None, None] * (p.unsqueeze(-1) * p.unsqueeze(-2) + torch.diag(a2) / 3.0)
    Jp = torch.zeros_like(J)
    Jp[:, :3, :3] = S
    Jp[:, :3, 3] = m[:, None] * p
    Jp[:, 3, :3] = m[:, None] * p
    Jp[:, 3, 3] = m
    return _decompose_pseudo_inertia_J(J + Jp)


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
class whole_body_payload:
    """A payload rigidly on the base that moves the WHOLE robot's COM.

    Per call (use ``mode="reset"``): ``zero_frac`` of ``env_ids`` carry nothing
    (nominal base); the rest carry ``m_p ~ U(mass_range)`` placed so that the
    robot's COM moves by ``delta ~ U(com_shift_x/y/z)`` [m, base frame] from its
    nominal position ``c0`` (default joint pose):
    ``p = c0 + delta (M0 + m_p) / m_p`` (:func:`payload_position_for_com_shift`).
    The base's mass, COM and inertia become those of base + box
    (:func:`add_box_payload`); ``half_size`` matches the eval payload box
    (``scripts/_scene_load.py``).

    ``pseudo_inertia`` with a COM shift ``t`` moves only the base's own COM: at
    the problem statement's 7 cm on an 8 kg base the whole 22.9 kg robot moves
    about 2.5 cm. Here ``delta`` IS the whole-robot shift.

    ``exempt_speed_exam``: envs in the speed exam's mean-action group
    (``env._xt_speed_exam_env``, see ``speed_from_tracking``) carry nothing, so
    the fleet speed cap keeps measuring the nominal robot.

    ``payload_kg`` / ``com_shift`` [num_envs, (3)]: the last draw per env.
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        params = cfg.params
        asset_cfg = params["asset_cfg"]
        self._asset = env.scene[asset_cfg.name]
        self._body = _get_entity_indices(self._asset.indexing, asset_cfg, "body", False)
        if self._body.numel() != 1:
            raise ValueError(f"whole_body_payload: select exactly one body, got {self._body.numel()}")
        self._c0: torch.Tensor | None = None
        self._m0: float | None = None
        self.payload_kg = torch.zeros(env.num_envs, device=env.device)
        self.com_shift = torch.zeros(env.num_envs, 3, device=env.device)

    def nominal_com(self, env: "ManagerBasedRlEnv") -> tuple[torch.Tensor, float]:
        """Robot COM in the base frame at the default joint pose, and the robot
        mass, from the unrandomized CPU model (computed once)."""
        if self._c0 is None:
            m = env.sim.mj_model
            d = mujoco.MjData(m)
            mujoco.mj_resetData(m, d)
            idx = self._asset.indexing
            fq = idx.free_joint_q_adr.cpu().numpy()
            if fq.size:
                d.qpos[fq[:3]] = 0.0
                d.qpos[fq[3:7]] = (1.0, 0.0, 0.0, 0.0)
            d.qpos[idx.joint_q_adr.cpu().numpy()] = self._asset.data.default_joint_pos[0].cpu().numpy()
            mujoco.mj_kinematics(m, d)
            ids = idx.body_ids.cpu().numpy()
            mass = m.body_mass[ids]
            com_w = (mass[:, None] * d.xipos[ids]).sum(axis=0) / mass.sum()
            b = int(self._body[0])
            c0 = d.xmat[b].reshape(3, 3).T @ (com_w - d.xpos[b])
            self._c0 = torch.tensor(c0, dtype=torch.float32, device=env.device)
            self._m0 = float(mass.sum())
        assert self._m0 is not None
        return self._c0, self._m0

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        mass_range: tuple[float, float],
        com_shift_x: tuple[float, float],
        com_shift_y: tuple[float, float],
        com_shift_z: tuple[float, float],
        zero_frac: float = 0.0,
        half_size: tuple[float, float, float] = (0.10, 0.08, 0.05),
        exempt_speed_exam: bool = True,
        corner_frac: float = 0.0,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
        stack: bool = False,
    ) -> None:
        """``stack=True``: an env in a stack episode of intensity ``s`` (:func:`stack_intensity`) always carries,
        and its COM shift sits on a corner (as below) with probability ``min(s, 1)``. Off (default) = unchanged.

        ``corner_frac``: share of the carrying envs whose COM shift sits on a
        corner of the box instead of inside it: x and y each at a random end of
        their range, z at the top of its range (the eval's ``stack`` case, +7 /
        +7 / +14 cm, which independent uniform draws almost never produce).
        0 keeps the uniform draw (and its random-number stream) as before."""
        del asset_cfg  # resolved at init
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
        env_ids = env_ids.to(env.device, dtype=torch.long)
        n = env_ids.numel()
        if n == 0:
            return
        c0, m0 = self.nominal_com(env)
        dev = env.device

        def u(r: tuple[float, float]) -> torch.Tensor:
            return float(r[0]) + torch.rand(n, device=dev) * (float(r[1]) - float(r[0]))

        carry = torch.rand(n, device=dev) >= float(zero_frac)
        exam = getattr(env, "_xt_speed_exam_env", None)
        if exempt_speed_exam and exam is not None and exam.shape == (env.num_envs,):
            carry &= ~exam.to(dev)[env_ids]
        m_p = torch.where(carry, u(mass_range), torch.zeros(n, device=dev))
        delta = torch.stack((u(com_shift_x), u(com_shift_y), u(com_shift_z)), dim=1)
        if corner_frac > 0.0:
            def end(r: tuple[float, float]) -> torch.Tensor:
                return torch.where(torch.rand(n, device=dev) < 0.5, float(r[0]), float(r[1]))

            corner_delta = torch.stack(
                (end(com_shift_x), end(com_shift_y), torch.full((n,), float(com_shift_z[1]), device=dev)), dim=1
            )
            corner = (torch.rand(n, device=dev) < float(corner_frac)).unsqueeze(1)
            delta = torch.where(corner, corner_delta, delta)
        if stack:
            s = stack_intensity(env, env_ids)
            in_stack = s > 0.0
            if bool(in_stack.any()):
                carry = carry | in_stack
                m_p = torch.where(in_stack, u(mass_range), m_p)

                def end_s(r: tuple[float, float]) -> torch.Tensor:
                    return torch.where(torch.rand(n, device=dev) < 0.5, float(r[0]), float(r[1]))

                corner_s = torch.stack(
                    (end_s(com_shift_x), end_s(com_shift_y), torch.full((n,), float(com_shift_z[1]), device=dev)), dim=1
                )
                at_corner = in_stack & (torch.rand(n, device=dev) < s.clamp(max=1.0))
                delta = torch.where(at_corner.unsqueeze(1), corner_s, delta)
        delta = delta * carry.unsqueeze(1).float()
        p = payload_position_for_com_shift(c0, m0, m_p.clamp_min(1e-6), delta)

        body = self._body.to(dev, dtype=torch.long)
        ids_i = env_ids.to(torch.int)
        d_mass = _select_default_values(env, "body_mass", ids_i, body)[:, 0]
        d_ipos = _select_default_values(env, "body_ipos", ids_i, body)[:, 0]
        d_inertia = _select_default_values(env, "body_inertia", ids_i, body)[:, 0]
        d_iquat = _select_default_values(env, "body_iquat", ids_i, body)[:, 0]
        mass, ipos, inertia, iquat = add_box_payload(d_mass, d_ipos, d_inertia, d_iquat, m_p, p, half_size)
        keep = carry.unsqueeze(1)
        mass = torch.where(carry, mass, d_mass)
        ipos = torch.where(keep, ipos, d_ipos)
        inertia = torch.where(keep, inertia, d_inertia)
        iquat = torch.where(keep, iquat, d_iquat)

        b = int(body[0])
        model = env.sim.model
        model.body_mass[env_ids, b] = mass.to(model.body_mass.dtype)
        model.body_ipos[env_ids, b] = ipos.to(model.body_ipos.dtype)
        model.body_inertia[env_ids, b] = inertia.to(model.body_inertia.dtype)
        model.body_iquat[env_ids, b] = iquat.to(model.body_iquat.dtype)
        self.payload_kg[env_ids] = m_p
        self.com_shift[env_ids] = delta


def payload_kg(env: "ManagerBasedRlEnv", event_name: str = "payload") -> torch.Tensor | None:
    """``[num_envs]`` payload [kg] of each env's last :class:`whole_body_payload`
    draw; None when ``event_name`` is not such a term."""
    try:
        func = env.event_manager.get_term_cfg(event_name).func
    except (KeyError, ValueError, AttributeError):
        return None
    return getattr(func, "payload_kg", None)


# --------------------------------------------------------------------------- friction
def friction_mix_values(
    n: int, n_geoms: int, ranges: tuple[float, float], per_geom_frac: float, device
) -> torch.Tensor:
    """``[n, n_geoms]`` friction draws: one value shared by all geoms of an env,
    except ``per_geom_frac`` of the envs where each geom draws its own (split
    friction under the wheels)."""
    lo, hi = float(ranges[0]), float(ranges[1])
    shared = lo + torch.rand(n, 1, device=device) * (hi - lo)
    own = lo + torch.rand(n, n_geoms, device=device) * (hi - lo)
    split = torch.rand(n, 1, device=device) < float(per_geom_frac)
    return torch.where(split, own, shared.expand(n, n_geoms))


@requires_model_fields("geom_friction")
def wheel_friction_mix(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    ranges: tuple[float, float],
    per_geom_frac: float = 0.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Sliding friction of the selected geoms (the wheels) set to
    :func:`friction_mix_values`. As a ``reset`` term it re-draws the ground
    each episode; as an ``interval`` term it changes it mid-run, so the policy
    meets a slip and the speed loss that follows it. Axis 0 only (the wheels'
    contacts are condim 3); the wheel geoms' priority makes their value the
    contact's."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return
    geoms = _get_entity_indices(asset.indexing, asset_cfg, "geom", False).to(env.device, dtype=torch.long)
    vals = friction_mix_values(env_ids.numel(), geoms.numel(), ranges, per_geom_frac, env.device)
    env_grid, geom_grid = torch.meshgrid(env_ids, geoms, indexing="ij")
    field = env.sim.model.geom_friction
    field[env_grid, geom_grid, 0] = vals.to(field.dtype)


def terrain_difficulty(env: "ManagerBasedRlEnv", env_ids: torch.Tensor) -> torch.Tensor:
    """Terrain row of ``env_ids`` as a fraction of the last row, in [0, 1] (the
    row-to-difficulty map of ``speed_from_terrain_level``). Zeros without a
    terrain curriculum (flat plane, play)."""
    terrain = env.scene.terrain
    levels = getattr(terrain, "terrain_levels", None) if terrain is not None else None
    if levels is None:
        return torch.zeros(len(env_ids), device=env.device)
    span = max(int(terrain.max_terrain_level) - 1, 1)
    return (levels[env_ids].float() / span).clamp(0.0, 1.0).to(env.device)


def stack_intensity(env: "ManagerBasedRlEnv", env_ids: torch.Tensor) -> torch.Tensor:
    """``[len(env_ids)]`` stacked-disturbance intensity of the envs' current episodes (0 = not a stack
    episode), from :func:`.curriculums.stack_levels`; zeros when no stack curriculum runs."""
    from .curriculums import stack_scale  # noqa: PLC0415 (curriculums imports this module lazily)

    ids = env_ids.to(env.device, dtype=torch.long)
    sc = stack_scale(env)
    return torch.zeros(ids.numel(), device=env.device) if sc is None else sc[ids]


def speed_exam_env_mask(env: "ManagerBasedRlEnv", env_ids: torch.Tensor) -> torch.Tensor:
    """``[len(env_ids)]`` bool: env is in the speed exam's fixed group
    (``env._xt_speed_exam_env``, built by ``speed_from_tracking`` with
    ``exam_env_frac``). All False before the group exists."""
    exam = getattr(env, "_xt_speed_exam_env", None)
    ids = env_ids.to(env.device, dtype=torch.long)
    if exam is None or exam.shape != (env.num_envs,):
        return torch.zeros(ids.numel(), dtype=torch.bool, device=env.device)
    return exam.to(env.device)[ids]


def terrain_column_mask(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, names: tuple[str, ...]) -> torch.Tensor:
    """``[len(env_ids)]`` bool: env stands on one of the sub-terrain columns
    ``names``. All True without a curriculum terrain grid (play/eval: random
    tiles, no column meaning)."""
    ids = env_ids.to(env.device, dtype=torch.long)
    terrain = getattr(env.scene, "terrain", None)
    gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
    if terrain is None or gen is None or not gen.curriculum:
        return torch.ones(ids.numel(), dtype=torch.bool, device=env.device)
    cols = list(gen.sub_terrains.keys())
    unknown = sorted(set(names) - set(cols))
    if unknown:
        raise ValueError(f"terrain names {unknown} not in sub_terrains {cols}")
    allowed = torch.tensor([cols.index(n) for n in names], device=env.device)
    return torch.isin(terrain.terrain_types[ids].long(), allowed)


def sprint_env_mask(
    env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str, terrains: tuple[str, ...]
) -> torch.Tensor:
    """``[len(env_ids)]`` bool: env is in ``command_name``'s sprint lane and on
    one of ``terrains``. All False when the command has no sprint lane."""
    ids = env_ids.to(env.device, dtype=torch.long)
    term = env.command_manager.get_term(command_name)
    flag = getattr(term, "is_sprint_env", None)
    if flag is None:
        return torch.zeros(ids.numel(), dtype=torch.bool, device=env.device)
    return flag[ids] & terrain_column_mask(env, ids, terrains)


@requires_model_fields("geom_friction")
def wheel_friction_by_level(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    easy_range: tuple[float, float],
    hard_range: tuple[float, float],
    easy_split_frac: float = 0.0,
    hard_split_frac: float = 0.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    exempt_speed_exam: bool = False,
    stack_range: tuple[float, float] | None = None,
) -> None:
    """``stack_range`` (None = off): in a stack episode of intensity ``s`` (:func:`stack_intensity`) the
    range moves from the row's toward ``stack_range`` by ``min(s, 1)`` (the sweep's stack draws 0.3-1.0).

    :func:`wheel_friction_mix` whose range and split-friction share move
    from ``easy_*`` on terrain row 0 to ``hard_*`` on the last row
    (:func:`terrain_difficulty`, linear), so friction gets harder as an env
    climbs the terrain curriculum.

    ``exempt_speed_exam=True``: envs in the speed exam's group
    (:func:`speed_exam_env_mask`) draw the row-0 (``easy_*``) values on every
    row, so the exam scores tracking at nominal grip, not at the row's."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return
    geoms = _get_entity_indices(asset.indexing, asset_cfg, "geom", False).to(env.device, dtype=torch.long)
    n, g = env_ids.numel(), geoms.numel()
    d = terrain_difficulty(env, env_ids)
    if exempt_speed_exam:
        d = torch.where(speed_exam_env_mask(env, env_ids), torch.zeros_like(d), d)
    d = d.unsqueeze(1)
    lo = easy_range[0] + d * (hard_range[0] - easy_range[0])
    hi = easy_range[1] + d * (hard_range[1] - easy_range[1])
    if stack_range is not None:
        s = stack_intensity(env, env_ids).clamp(max=1.0).unsqueeze(1)
        lo = lo + s * (float(stack_range[0]) - lo)
        hi = hi + s * (float(stack_range[1]) - hi)
    split_frac = easy_split_frac + d * (hard_split_frac - easy_split_frac)
    shared = lo + torch.rand(n, 1, device=env.device) * (hi - lo)
    own = lo + torch.rand(n, g, device=env.device) * (hi - lo)
    split = torch.rand(n, 1, device=env.device) < split_frac
    vals = torch.where(split, own, shared.expand(n, g))
    env_grid, geom_grid = torch.meshgrid(env_ids, geoms, indexing="ij")
    field = env.sim.model.geom_friction
    field[env_grid, geom_grid, 0] = vals.to(field.dtype)


# --------------------------------------------------------------------------- latency
def actuator_latency(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    min_lag: int = 0,
    default_max_lag: int = 4,
    exempt_speed_exam: bool = True,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    stack_lag: tuple[int, int] | None = None,
) -> None:
    """``stack_lag`` (None = off): an env in a stack episode draws its lag from ``U{stack_lag}`` physics steps
    instead (the sweep's stack holds 20 ms = 4 steps at 5 ms; ``latency_30ms`` is 6).

    One actuator latency per episode (``mode="reset"``), the same on every
    delayed actuator (legs and wheels share one command channel, as in the
    sweep's ``--latency-ms``): ``lag ~ U{min_lag .. L}`` physics steps, with
    ``L = env._xt_latency_max_lag`` from :func:`.curriculums.latency_levels`
    (``default_max_lag`` before it runs). Each actuator clamps it to its own
    configured ``[delay_min_lag, delay_max_lag]``. The actuators must hold the
    lag through the episode (``delay_hold_prob=1``), or it is resampled every
    physics step. Speed-exam envs (``env._xt_speed_exam_env``) get ``min_lag``,
    so the fleet speed cap keeps measuring the nominal robot.

    Runs after ``scene.reset``, which zeroes the reset envs' lags."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return
    hi = int(getattr(env, "_xt_latency_max_lag", default_max_lag))
    lags = torch.randint(int(min_lag), max(hi, int(min_lag)) + 1, (env_ids.numel(),), device=env.device)
    if stack_lag is not None:
        s_lags = torch.randint(int(stack_lag[0]), int(stack_lag[1]) + 1, (env_ids.numel(),), device=env.device)
        lags = torch.where(stack_intensity(env, env_ids) > 0.0, s_lags, lags)
    exam = getattr(env, "_xt_speed_exam_env", None)
    if exempt_speed_exam and exam is not None and exam.shape == (env.num_envs,):
        lags = torch.where(exam.to(env.device)[env_ids], torch.full_like(lags, int(min_lag)), lags)
    for act in env.scene[asset_cfg.name].actuators:
        if act.has_delay:
            act.set_lags(lags, env_ids)


def measured_motor_scatter(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    torque_range: tuple[float, float] = (0.92, 1.08),
    speed_range: tuple[float, float] = (0.95, 1.03),
    brake_mix_range: tuple[float, float] = (0.0, 1.0),
    exempt_speed_exam: bool = True,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Unit scatter of the measured leg motors (``mode="reset"``), for every
    :class:`xterra_loco.mjlab.actuator.MeasuredDcMotorActuator`:

    * ``torque_scale ~ U(torque_range)`` per env and joint: the 12 dyno units
      scatter about +-3 N.m around the 38.7 N.m P50 plateau (~8 %);
    * ``speed_scale ~ U(speed_range)`` per env (one battery, all joints sag
      together): stretches the speed axis of the curve;
    * ``brake_mix ~ U(brake_mix_range)`` per env: the braking limit between the
      full continuous torque (0) and the motoring curve mirrored (1); there is no
      braking-side data yet.

    Speed-exam envs (``env._xt_speed_exam_env``) get the nominal motor (1, 1,
    mirrored braking), so the fleet speed cap keeps measuring the P50 robot.
    Writes in place: fused actuator groups alias these tensors."""
    from xterra_loco.mjlab.actuator import MeasuredDcMotorActuator

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return
    n = env_ids.numel()
    exam = getattr(env, "_xt_speed_exam_env", None)
    nominal = torch.zeros(n, dtype=torch.bool, device=env.device)
    if exempt_speed_exam and exam is not None and exam.shape == (env.num_envs,):
        nominal = exam.to(env.device)[env_ids]
    speed = torch.empty(n, 1, device=env.device).uniform_(*speed_range)
    brake = torch.empty(n, 1, device=env.device).uniform_(*brake_mix_range)
    speed = torch.where(nominal[:, None], torch.ones_like(speed), speed)
    brake = torch.where(nominal[:, None], torch.ones_like(brake), brake)
    for act in env.scene[asset_cfg.name].actuators:
        if not isinstance(act, MeasuredDcMotorActuator):
            continue
        j = act.torque_scale.shape[1]
        torque = torch.empty(n, j, device=env.device).uniform_(*torque_range)
        torque = torch.where(nominal[:, None], torch.ones_like(torque), torque)
        act.torque_scale[env_ids] = torque
        act.speed_scale[env_ids] = speed.expand(n, j)
        act.brake_mix[env_ids] = brake.expand(n, j)
