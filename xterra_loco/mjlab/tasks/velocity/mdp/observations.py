"""Custom observation functions for xTerra velocity tracking.

These supplement MJLab's built-in observations with xTerra-specific terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass
class IjGridPatternCfg:
    """Square grid of downward rays in ``ij`` cell order (y fastest).

    mjlab's ``GridPatternCfg`` flattens with ``indexing="xy"`` (x fastest) —
    TRANSPOSED relative to the ``foot_terrain_height_history`` target and the
    sim2sim decoder viz, which both use ``indexing="ij"``. The centre cell sits
    at flat index ``patch_size**2 // 2`` either way.
    """

    patch_size: int = 3
    spacing: float = 0.10
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)

    def generate_rays(self, mj_model: Any, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        del mj_model
        half = (self.patch_size - 1) / 2.0
        line = (
            torch.arange(self.patch_size, device=device, dtype=torch.float32) - half
        ) * self.spacing
        grid_x, grid_y = torch.meshgrid(line, line, indexing="ij")
        n = self.patch_size ** 2
        offsets = torch.zeros((n, 3), device=device, dtype=torch.float32)
        offsets[:, 0] = grid_x.reshape(-1)
        offsets[:, 1] = grid_y.reshape(-1)
        direction = torch.tensor(self.direction, device=device, dtype=torch.float32)
        direction = direction / direction.norm()
        return offsets, direction.unsqueeze(0).expand(n, 3).clone()


@dataclass
class ElevatedPatternCfg:
    """Wrap any ray pattern, lifting the ray ORIGINS by ``origin_height`` [m].

    mjlab ray origins sit at the physical frame position (a foot site is
    ~2.5 cm above ground), so any terrain cell rising above the frame — a stair
    riser ahead, an uphill slope cell — starts its ray INSIDE the terrain
    volume: heightfield tiles then report their base prism (metres-wrong
    ground) and box tiles hit backfaces (clearance censored to 0).
    ``TerrainHeightSensor`` computes ``heights = frame_z - hit_z`` from the
    FRAME position, not the ray origin, so elevating the origin fixes hit
    validity without changing the clearance semantics.
    """

    inner: Any
    origin_height: float = 2.0

    def generate_rays(self, mj_model: Any, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        offsets, directions = self.inner.generate_rays(mj_model, device)
        offsets = offsets.clone()
        offsets[:, 2] += self.origin_height
        return offsets, directions


def joint_pos_rel_without_wheel(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    wheel_joint_names: tuple[str, ...] = (".*_wheel_joint",),
    biased: bool = False,
) -> torch.Tensor:
    """``joint_pos_rel`` over ``asset_cfg`` with the wheel columns zeroed.

    A spinning wheel's absolute angle is unbounded and meaningless, so its
    columns are zeroed; the full 16-slot interleaved layout is kept (same order
    as ``joint_vel`` and ``actions``). Deploy contract: the controller feeds
    literal zeros in the wheel slots via ``zero_dof_pos``.

    NOTE: the observation manager applies term noise AFTER this function, so
    under corrupted training the wheel columns carry noise around zero rather
    than exact zeros — the policy is trained robust to that gap.
    """
    asset: Entity = env.scene[asset_cfg.name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    jnt_ids = asset_cfg.joint_ids
    # biased: encoder-calibration DR — actor reads joint_pos_biased, critic
    # the true positions.
    joint_pos = asset.data.joint_pos_biased if biased else asset.data.joint_pos
    jp = joint_pos[:, jnt_ids] - default_joint_pos[:, jnt_ids]

    cols = getattr(env, "_xt_wheel_zero_cols", None)
    if cols is None:
        # Resolve which columns of the sliced obs are wheel joints, once.
        if isinstance(jnt_ids, slice):
            sel_names = list(asset.joint_names)
        else:
            sel_names = [asset.joint_names[i] for i in jnt_ids]
        import re

        patterns = [re.compile(p) for p in wheel_joint_names]
        cols = [
            i
            for i, n in enumerate(sel_names)
            if any(p.fullmatch(n) for p in patterns)
        ]
        assert cols, f"no wheel joints matched {wheel_joint_names} in {sel_names}"
        env._xt_wheel_zero_cols = cols

    jp = jp.clone()
    jp[:, cols] = 0.0
    return jp


def foot_terrain_height_history(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    sensor_name: str = "foot_terrain_patch",
    history_len: int = 4,
    stride: int = 4,
) -> torch.Tensor:
    """Privileged terrain-memory **target** (supervision label for the
    estimator's terrain head).

    Per step, ``sensor_name`` (a ``TerrainHeightSensor`` with
    ``reduction="none"``, one frame per foot site FL/FR/RL/RR, a patch
    ``GridPatternCfg`` and ``ray_alignment="yaw"``) yields per-ray clearances
    ``[B, F, P]``. Ground height is ``site_z − clearance``, and the whole patch
    is expressed relative to the mean of the four under-foot (centre-cell)
    heights — offset-invariant (3×3 grid ⇒ ``4·9 = 36`` dims per frame).

    Sensor requirements:

    * pattern MUST be ``ElevatedPatternCfg(IjGridPatternCfg(...))`` — the
      elevated origin keeps rays outside terrain rising above the foot (else
      those cells read the heightfield base prism or a censored backface,
      metres wrong), and ``ij`` cell order matches the target and decoder viz.
    * MUST restrict raycasting to the terrain (``include_geom_groups=(0,)``):
      elevated origins put the whole robot under the rays, and the default
      group set includes opaque group-2 visual meshes whose trunk/thigh hits
      fake +0.3..0.7 m walls in the target.

    Ray misses are detected from the raw ``distances`` (< 0 = no hit, covering
    both the partial-miss ``max_distance`` sentinel and the all-miss
    ``frame_z`` fallback) and repaired to ground = the foot's own z.

    Known deviation: patch yaw comes from each foot SITE, not the base. Hip
    roll composed with leg pitch tilts the projected site x-axis ~±3.7° at the
    nominal pose, i.e. ≤ ~0.01 m cell-offset error at the 0.14 m corner-cell
    radius — well under the 0.10 m cell pitch.

    A ring buffer keeps the last ``(history_len−1)·stride + 1`` descriptors;
    the obs stacks ``[d_t, d_{t−stride}, …]`` newest-first
    (``history_len · F · P`` dims — 144 with the defaults). The ring advances
    once per control step (guarded by ``common_step_counter``); freshly-reset
    envs have every slot filled with the current descriptor, so a teleport
    never injects a phantom past.

    **Contract:** this term must be the LAST critic obs term and the
    estimator's ``terrain_target_dim`` must equal its width — the terrain head
    slices its target from the tail of the critic obs.
    """
    sensor = env.scene[sensor_name]
    heights = sensor.data.heights  # [B, F, P] clearance = frame_z - hit_z
    asset: Entity = env.scene[asset_cfg.name]
    site_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # [B, F]
    ground = site_z.unsqueeze(-1) - heights  # [B, F, P] absolute ground z
    # Repair ray misses to ground = the foot's own z. Detect them from the RAW
    # distances (< 0 = no hit), never from the substituted clearance values,
    # which differ by miss mode (partial miss -> max_distance sentinel, a fake
    # 10 m hole; all rays of a frame missing -> frame_z, fake ground at z=0).
    miss = (sensor.data.distances < 0).view_as(heights)
    ground = torch.where(miss, site_z.unsqueeze(-1).expand_as(ground), ground)

    num_envs, num_feet, num_pts = ground.shape
    # Centre cell = under-foot height (odd-sized symmetric grid, so the
    # zero-offset ray is at index P//2); patch is relative to the mean of the
    # four under-foot heights.
    centre = ground[:, :, num_pts // 2]  # [B, F]
    mean_ground = centre.mean(dim=1).view(num_envs, 1, 1)
    d = (ground - mean_ground).reshape(num_envs, num_feet * num_pts)  # [B, F·P]

    desc_dim = d.shape[1]
    buf_len = (history_len - 1) * stride + 1
    buf = getattr(env, "_xt_foot_terrain_hist_buf", None)
    step_now = int(env.common_step_counter)
    just_reset = env.episode_length_buf <= 1
    if buf is None or buf.shape[0] != num_envs or buf.shape[1] != buf_len or buf.shape[2] != desc_dim:
        buf = d.unsqueeze(1).expand(num_envs, buf_len, desc_dim).contiguous()
        env._xt_foot_terrain_hist_buf = buf
        env._xt_foot_terrain_hist_step = step_now
    elif getattr(env, "_xt_foot_terrain_hist_step", None) != step_now:
        buf = torch.cat([d.unsqueeze(1), buf[:, :-1]], dim=1)
        if torch.any(just_reset):
            buf[just_reset] = d[just_reset].unsqueeze(1).expand(-1, buf_len, -1)
        env._xt_foot_terrain_hist_buf = buf
        env._xt_foot_terrain_hist_step = step_now
    else:
        # Repeat compute within the same control step: don't advance the ring,
        # but envs reset since the first compute still purge their history.
        if torch.any(just_reset):
            buf[just_reset] = d[just_reset].unsqueeze(1).expand(-1, buf_len, -1)

    idx = torch.arange(0, history_len * stride, stride, device=env.device)
    return buf[:, idx, :].reshape(num_envs, history_len * desc_dim)


def payload_system_privileged(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
    mass_norm: float = 20.0,
    system_mass_norm: float = 40.0,
    com_norm: tuple[float, float, float] = (0.30, 0.20, 0.25),
    inertia_norm: float = 1.0,
) -> torch.Tensor:
    """Normalized payload/system descriptor for the CRITIC only (8 values).

    Layout and normalizers::

        [0]    applied payload mass / 20
        [1]    total system mass / 40
        [2:5]  system COM in the base body frame / (0.30, 0.20, 0.25)
        [5:8]  system principal moments / 1.0

    Read straight off the randomized MuJoCo model: the live payload path
    (``pseudo_inertia_with_zero_frac``) declares ``body_mass`` / ``body_ipos`` /
    ``body_inertia`` / ``body_iquat`` via ``requires_model_fields``, so the
    composite base body already carries the perturbed mass, COM and moments.

    "Applied payload mass" is the base body's mass ABOVE its pristine value
    (``sim.get_default_field``, the pre-randomization compiled model — not the
    live per-env array). It is SIGNED: a draw that scales the base down makes it
    negative, and nothing downstream assumes a sign.
    """
    asset: Entity = env.scene[asset_cfg.name]
    row = getattr(env, "_xt_payload_obs_row", None)
    if row is None:
        name = asset_cfg.body_names[0] if asset_cfg.body_names else "base"
        local_idx = list(asset.body_names).index(name)
        row = int(asset.indexing.body_ids[local_idx])
        env._xt_payload_obs_row = row

    model = env.sim.model
    # Pristine (pre-randomization) masses, shape [nbody]; the live arrays are
    # per-env, shape [num_envs, nbody].
    default_mass = env.sim.get_default_field("body_mass")

    base_mass = model.body_mass[:, row]                       # [B]
    payload = (base_mass - default_mass[row])[:, None] / mass_norm

    body_ids = asset.indexing.body_ids
    system_mass = model.body_mass[:, body_ids].sum(dim=1, keepdim=True)
    system_mass = system_mass / system_mass_norm

    com = model.body_ipos[:, row, :] / torch.tensor(
        com_norm, device=env.device, dtype=torch.float32
    )
    inertia = model.body_inertia[:, row, :] / inertia_norm

    return torch.cat((payload, system_mass, com, inertia), dim=1)


def wheel_friction_privileged(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    norm: float = 1.0,
) -> torch.Tensor:
    """Sliding friction coefficient of each ``asset_cfg.geom_names`` geom / ``norm``
    (CRITIC only; the actor cannot measure it). Read off the live per-env model,
    so it follows :func:`..domain_randomization.wheel_friction_by_level` resets
    and mid-episode friction changes."""
    asset: Entity = env.scene[asset_cfg.name]
    geoms = asset.indexing.geom_ids[asset_cfg.geom_ids]
    return env.sim.model.geom_friction[:, geoms, 0] / norm


def base_external_wrench_privileged(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
    force_norm: float = 300.0,
    torque_norm: float = 1.5,
) -> torch.Tensor:
    """External force / ``force_norm`` and torque / ``torque_norm`` on the body
    ``asset_cfg.body_names[0]``, in its own frame (CRITIC only, 6 values): the
    push and yaw-moment events' ``xfrc_applied``, which is world frame and stays
    set until the event clears it. Zero between pushes."""
    from mjlab.utils.lab_api.math import quat_apply_inverse  # noqa: PLC0415

    asset: Entity = env.scene[asset_cfg.name]
    name = asset_cfg.body_names[0] if asset_cfg.body_names else "base"
    local = list(asset.body_names).index(name)
    xfrc = env.sim.data.xfrc_applied[:, int(asset.indexing.body_ids[local]), :]  # [B, 6] world
    quat = asset.data.body_link_quat_w[:, local]
    f = quat_apply_inverse(quat, xfrc[:, :3]) / force_norm
    t = quat_apply_inverse(quat, xfrc[:, 3:]) / torque_norm
    return torch.cat((f, t), dim=1)


def gait_phase_target(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    tau_max: float = 0.75,
    contact_force: float = 10.0,
) -> torch.Tensor:
    """Gait-phase label for the actor's phase estimator (training only, 8 values).

    ``[contact x 4, tau / tau_max x 4]``, legs in ``site_cfg`` order (FL, FR,
    RL, RR):

    * ``contact``: 1 if any force-history sample of the wheel is above
      ``contact_force`` [N] this step (the stride rewards' contact test);
    * ``tau``: seconds since that leg's last touchdown (the stride clock of
      :func:`..rewards._stride_state`, which ``sprint_joint_ref_to`` divides by
      the reference period), clamped to ``[0, tau_max]``; a leg that has not
      touched down yet this episode reads ``tau_max`` ("long ago").

    Both are functions of the simulator's contacts, which the actor does not
    observe, so this group may only be a REGRESSION TARGET (``MoeActor``'s
    ``phase_target_group``), never an actor input. ``tau`` is the physical time,
    not ``tau / period``: the estimator reads the command-free history, so it
    cannot know the commanded period; the actor's gate and experts see the
    command and can combine the two.
    """
    from .rewards import _stride_state  # noqa: PLC0415  (rewards imports this module's package)

    _stride_state(env, sensor_name, site_cfg, contact_force=contact_force)
    st = env._xt_stride
    fh = env.scene[sensor_name].data.force_history
    assert fh is not None
    contact = (torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force).float()  # [B, 4]
    now = (env.episode_length_buf.float() * env.step_dt)[:, None]
    tau = torch.nan_to_num(now - st["td_t"], nan=float(tau_max))
    tau = torch.clamp(tau, 0.0, float(tau_max)) / float(tau_max)
    return torch.cat((contact, tau), dim=1)


def generated_commands(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    """mjlab's ``generated_commands`` as the actor sees it: the command term's
    ``observed_command`` where it has one (``XTerraVelocityCommand``: for envs
    over-asked at their last resample, see ``terrain_cap_overask_frac``, the
    command before a terrain cap cut it), else its ``command``.

    Named as mjlab's term so ``deploy.yaml`` (which records each actor term's
    function name) stays the same: with nothing over-asked, as in play and on
    the robot, where the command is what the operator sent, it returns exactly
    what mjlab's does."""
    term = env.command_manager.get_term(command_name)
    return getattr(term, "observed_command", term.command)


DISTILL_ROUTE_DIM = 7
"""Width of :func:`distill_route`: ``[on_teacher_terrain, stack_scale, payload_kg, lag_steps, cmd_vx, cmd_vy, cmd_wz]``."""


def distill_route(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    terrains: tuple[str, ...] = ("flat",),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
    physical: bool = False,
) -> torch.Tensor:
    """Per-env facts the distillation loss routes on (``KickstartPPO``, DISTIL_PROGRESS.md §4.2); training only.

    ``[B, 7]``, raw units, no normalisation:

    * ``on_teacher_terrain``: 1 if the env's terrain column is one of ``terrains``
      (:func:`.domain_randomization.terrain_column_mask`; 1 everywhere without a curriculum grid). With
      ``physical`` it is the column of the tile UNDER THE BASE (:func:`.curriculums.tile_at`; 0 on the border):
      a sprinting robot leaves its 40 m spawn tile within seconds (``offtile_frac`` 0.5-0.6 in the csw_sprint
      line), so the spawn column labels the ground it runs on for only part of the episode (DISTIL_PROGRESS.md §7);
    * ``stack_scale``: this episode's stacked-disturbance intensity (:func:`.curriculums.stack_scale`, 0 = not a
      stack episode, 0 without the stack curriculum);
    * ``payload_kg``: payload mass on the base above its pristine mass (:func:`payload_system_privileged`);
    * ``lag_steps``: the actuator delay of the first delayed actuator, in physics steps (0 without delays);
    * ``cmd_vx, cmd_vy, cmd_wz``: the command the env is tracking (``command_name``'s ``command``, not the
      over-asked ``observed_command``).

    Privileged (terrain, payload, latency): it may feed the loss, never the actor or the critic."""
    from .curriculums import stack_scale  # noqa: PLC0415
    from .domain_randomization import terrain_column_mask  # noqa: PLC0415

    n, dev = env.num_envs, env.device
    on = terrain_column_mask(env, torch.arange(n, device=dev), tuple(terrains)).float()
    gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
    if physical and gen is not None and gen.curriculum and getattr(env.scene, "terrain", None) is not None:
        from .curriculums import tile_at  # noqa: PLC0415

        cols = list(gen.sub_terrains.keys())
        allowed = torch.tensor([cols.index(t) for t in terrains], device=dev)
        _r, c, on_grid = tile_at(env, env.scene[asset_cfg.name].data.root_link_pos_w[:, :2])
        on = (on_grid & torch.isin(c, allowed)).float()
    s = stack_scale(env)
    s = torch.zeros(n, device=dev) if s is None else s.float()
    payload = payload_system_privileged(env, asset_cfg=asset_cfg)[:, 0] * 20.0  # mass_norm 20
    lag = torch.zeros(n, device=dev)
    for act in env.scene[asset_cfg.name].actuators:
        buf = getattr(act, "_delay_buffer", None)
        if buf is not None and getattr(buf, "_current_lags", None) is not None:
            lag = buf._current_lags.float().reshape(n)
            break
    cmd = env.command_manager.get_term(command_name).command[:, :3].float()
    return torch.cat((on[:, None], s[:, None], payload[:, None], lag[:, None], cmd), dim=1)


def label_torque_bounds(
    env: ManagerBasedRlEnv,
    margin: float = 0.85,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``[B, 2 * A]``: per action dimension, the raw-action interval ``[lo..., hi...]`` whose PD torque stays inside
    ``margin`` of what the motor can give right now; training only (``KickstartPPO.label_bounds_obs_group``).

    For each action term (in the action manager's order, so the columns are the policy's action order) and each of
    its joints, the motor's own control law (``type(actuator).control_law`` with this env's parameters: PD gains,
    the DC or measured torque-speed curve, motor scatter, braking mix) is evaluated at the current joint position and
    speed with a target far above and far below, which gives the torque the motor can deliver each way,
    ``tau_max >= 0 >= tau_min`` (at speed one side can be small). The interval keeps ``margin`` of each:
    ``tau_hi = tau_max - (1 - margin) |tau_max|``, ``tau_lo = tau_min + (1 - margin) |tau_min|``. Inverted through the
    PD law (``tau = Kp (q* - q) - Kd dq`` for position terms, ``Kd (v* - v)`` for velocity terms) and the action map
    (``q* = a * scale + offset - encoder_bias``; ``v* = a * scale + offset``) it is the raw-action interval. A label
    clamped into it asks for at most ``margin`` of the motor's torque, so a teacher cannot pull the student onto the
    torque limit (organisers derate motors driven past their limit; DISTIL_PROGRESS.md §7). The actuator delay
    (5-25 ms) is ignored: the bound is for the state the label is computed in.
    """
    from mjlab.actuator.actuator import ActuatorCmd  # noqa: PLC0415
    from mjlab.envs.mdp.actions.actions import JointPositionAction, JointVelocityAction  # noqa: PLC0415

    asset = env.scene[asset_cfg.name]
    n, dev = env.num_envs, env.device
    q, dq = asset.data.joint_pos, asset.data.joint_vel
    nj = q.shape[1]
    tmax = torch.zeros(n, nj, device=dev)
    tmin = torch.zeros(n, nj, device=dev)
    kp = torch.zeros(n, nj, device=dev)
    kd = torch.ones(n, nj, device=dev)
    big = 1e4
    for act in asset.actuators:
        ids = act.target_ids
        params = {name: getattr(act, name) for name in act.param_names}
        z = torch.zeros(n, len(ids), device=dev)
        pos, vel = q[:, ids], dq[:, ids]
        for target, out in ((big, tmax), (-big, tmin)):
            cmd = ActuatorCmd(position_target=pos + target, velocity_target=vel + target, effort_target=z, pos=pos, vel=vel)
            out[:, ids] = type(act).control_law(params, cmd)
        kp[:, ids] = params["stiffness"]
        kd[:, ids] = params["damping"]
    m = 1.0 - float(margin)
    t_hi = tmax - m * tmax.abs()
    t_lo = tmin + m * tmin.abs()
    mid = 0.5 * (t_hi + t_lo)
    t_hi, t_lo = torch.maximum(t_hi, mid), torch.minimum(t_lo, mid)

    lo_cols, hi_cols = [], []
    for name in env.action_manager.active_terms:
        term = env.action_manager.get_term(name)
        ids = term.target_ids
        scale, offset = term.scale, term.offset
        if isinstance(term, JointPositionAction):
            bias = asset.data.encoder_bias[:, ids]
            k = kp[:, ids].clamp(min=1e-6)
            base = q[:, ids] + bias - offset
            lo = (base + (t_lo[:, ids] + kd[:, ids] * dq[:, ids]) / k) / scale
            hi = (base + (t_hi[:, ids] + kd[:, ids] * dq[:, ids]) / k) / scale
        elif isinstance(term, JointVelocityAction):
            k = kd[:, ids].clamp(min=1e-6)
            lo = (dq[:, ids] + t_lo[:, ids] / k - offset) / scale
            hi = (dq[:, ids] + t_hi[:, ids] / k - offset) / scale
        else:
            raise TypeError(f"label_torque_bounds: unsupported action term {name} ({type(term).__name__})")
        lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)  # a negative scale flips the interval
        lo_cols.append(lo)
        hi_cols.append(hi)
    return torch.cat((*lo_cols, *hi_cols), dim=1)
