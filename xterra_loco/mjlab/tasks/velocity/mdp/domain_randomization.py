"""xTerra-specific domain-randomization event wrappers.

mjlab's stock ``pseudo_inertia`` event draws every selected env from a single
range -- it cannot express a MIXTURE (most envs carrying a randomized payload, a
fixed fraction carrying none at all). This module adds that mixture on top of
``pseudo_inertia`` by splitting ``env_ids`` into two disjoint subsets and calling
the stock function once per subset. It also adds :class:`foot_impulse`, a
transient per-foot force disturbance.

Domain-randomisation magnitudes here are NOT scheduled on the training
iteration, except :func:`payload_on_top`'s ``envelope``, which the
``payload_envelope`` curriculum term ramps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
def payload_on_top(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    mass_range: tuple[float, float],
    com_shift_x: tuple[float, float],
    com_shift_y: tuple[float, float],
    com_shift_z: tuple[float, float],
    pos_min: tuple[float, float, float],
    pos_max: tuple[float, float, float],
    robot_mass: float,
    robot_com: tuple[float, float, float],
    half_size: tuple[float, float, float] = (0.10, 0.08, 0.05),
    zero_frac: float = 0.2,
    envelope: float = 1.0,
    edge_frac: float = 0.0,
    edge_mass_range: tuple[float, float] = (10.0, 15.0),
    edge_shift_frac: tuple[float, float] = (0.85, 1.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """A rigid box payload bolted to the trunk: mass, COM and inertia of the
    trunk become those of trunk + box, exactly (pseudo-inertia matrices add).

    Per env: mass ``m ~ U(mass_range)`` (0 in ``zero_frac`` of the envs), and a
    target shift of the WHOLE robot's COM ``s`` drawn per axis from
    ``com_shift_*``. The box is placed where it produces that shift,
    ``p = robot_com + s (robot_mass + m) / m`` in the base frame, then clamped
    to ``[pos_min, pos_max]`` (on top of the trunk, within reach of its
    mounts), so a light payload cannot be put metres away to fake a large
    shift. ``robot_com`` / ``robot_mass`` are the nominal robot's at its
    default stance, the reference ``eval_scenario_dhav1w.py --com-shift`` uses.

    ``envelope`` in (0, 1] scales the upper mass bound (from the lower) and
    every shift range; a curriculum term ramps it (``payload_envelope``).

    Edge lane: ``edge_frac`` of the envs (a share of all envs, disjoint from
    the ``zero_frac`` ones) carry ``m ~ U(edge_mass_range)`` and a shift at
    the edge of the envelope on every axis at once: per axis one of the
    range's two bounds (the non-zero one if a bound is 0, else either with
    equal odds) times ``U(edge_shift_frac)``. The uniform draw puts all three
    axes near their bounds together in under 1 % of the loaded envs. The
    envelope scales the edge shifts and the edge mass range's upper bound as
    it does the uniform ones. ``env._xt_payload_edge`` marks the edge envs
    (read by ``payload_fall_split``).

    Unlike :func:`pseudo_inertia_with_zero_frac` (trunk mass x e^{2 alpha},
    trunk COM moved by t), the added mass sits on top of the trunk, and the
    whole-robot COM shift is what is drawn: the trunk is only a third of the
    robot, so moving the trunk's COM by 7 cm moved the robot's by 2.5-3.9 cm.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)
    ent = _get_entity_indices(asset.indexing, asset_cfg, "body", False).to(env_ids.dtype)
    n, dev = env_ids.numel(), env.device

    def uniform(lo: float, hi: float) -> torch.Tensor:
        return lo + torch.rand(n, device=dev) * (hi - lo)

    lo_m, hi_m = mass_range
    m = uniform(lo_m, lo_m + envelope * (hi_m - lo_m))
    lane = torch.rand(n, device=dev)
    m = m * (lane >= zero_frac).float()
    shift = torch.stack(
        [uniform(lo * envelope, hi * envelope) for lo, hi in (com_shift_x, com_shift_y, com_shift_z)],
        dim=1,
    )
    edge = (lane >= zero_frac) & (lane < zero_frac + edge_frac)
    if bool(edge.any()):
        lo_e, hi_e = edge_mass_range
        m = torch.where(edge, uniform(lo_e, lo_e + envelope * (hi_e - lo_e)), m)
        cols = []
        for lo, hi in (com_shift_x, com_shift_y, com_shift_z):
            if lo == 0.0:
                bound = torch.full((n,), float(hi), device=dev)
            elif hi == 0.0:
                bound = torch.full((n,), float(lo), device=dev)
            else:
                bound = torch.where(torch.rand(n, device=dev) < 0.5, float(lo), float(hi))
            cols.append(bound * uniform(*edge_shift_frac) * envelope)
        shift = torch.where(edge.unsqueeze(1), torch.stack(cols, dim=1), shift)
    if not hasattr(env, "_xt_payload_edge"):
        env._xt_payload_edge = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
    env._xt_payload_edge[env_ids.long()] = edge
    com0 = torch.tensor(robot_com, device=dev)
    ratio = (robot_mass + m.clamp(min=1e-3)) / m.clamp(min=1e-3)
    pos = com0 + shift * ratio.unsqueeze(1)
    pos = torch.maximum(torch.minimum(pos, torch.tensor(pos_max, device=dev)), torch.tensor(pos_min, device=dev))

    def_mass = _select_default_values(env, "body_mass", env_ids, ent)
    def_ipos = _select_default_values(env, "body_ipos", env_ids, ent)
    def_inertia = _select_default_values(env, "body_inertia", env_ids, ent)
    def_iquat = _select_default_values(env, "body_iquat", env_ids, ent)
    j_trunk = _reconstruct_pseudo_inertia_J(def_mass, def_ipos, def_inertia, def_iquat)

    a, b, c = (float(h) for h in half_size)
    box = torch.tensor([b * b + c * c, a * a + c * c, a * a + b * b], device=dev) / 3.0
    nb = def_mass.shape[1]
    pm = m.to(def_mass.dtype).unsqueeze(1).expand(n, nb)
    j_box = _reconstruct_pseudo_inertia_J(
        pm,
        pos.to(def_ipos.dtype).unsqueeze(1).expand(n, nb, 3),
        pm.unsqueeze(-1) * box.to(def_inertia.dtype),
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev, dtype=def_iquat.dtype).expand(n, nb, 4),
    )
    mass, ipos, inertia, iquat = _decompose_pseudo_inertia_J(j_trunk + j_box)

    env_grid, ent_grid = torch.meshgrid(env_ids, ent, indexing="ij")
    env.sim.model.body_mass[env_grid, ent_grid] = mass
    env.sim.model.body_ipos[env_grid, ent_grid] = ipos
    env.sim.model.body_inertia[env_grid, ent_grid] = inertia
    env.sim.model.body_iquat[env_grid, ent_grid] = iquat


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


def actuator_damping(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    damping: float,
    asset_cfg: SceneEntityCfg,
) -> None:
    """Set the velocity gain (kd) of the actuators driving ``asset_cfg``'s
    joints to ``damping`` [N m s/rad], per env. For python-side PD / DC-motor
    actuators (``set_gains``); an actuator must drive only selected joints.

    Not ``dr.pd_gains``: it indexes ``asset.actuators`` (one object per
    actuator cfg) with ``asset_cfg.actuator_ids`` (one per MuJoCo actuator),
    so it cannot pick one actuator group. The actuator cfg is untouched, so
    ``deploy.yaml`` keeps its gains.
    """
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    names = set(asset.joint_names) if isinstance(ids, slice) else {asset.joint_names[i] for i in ids}
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    found = False
    for act in asset.actuators:
        targets = set(act.target_names)
        if not targets & names:
            continue
        if not targets <= names:
            raise ValueError(
                f"actuator_damping: actuator on {sorted(targets)} also drives joints "
                f"outside {sorted(names)}"
            )
        if not hasattr(act, "set_gains"):
            raise TypeError(f"actuator_damping: {type(act).__name__} has no set_gains")
        act.set_gains(env_ids, kd=torch.full((len(env_ids), len(targets)), float(damping), device=env.device))
        found = True
    if not found:
        raise ValueError(f"actuator_damping: no actuator drives {sorted(names)}")
