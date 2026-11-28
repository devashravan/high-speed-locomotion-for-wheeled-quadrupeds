"""Custom observation functions for xTerra velocity tracking.

These supplement MJLab's built-in observations with xTerra-specific terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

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


def base_lin_vel_minus_wheel_roll(
    env: ManagerBasedRlEnv,
    wheel_cfg: SceneEntityCfg,
    wheel_radius: float,
) -> torch.Tensor:
    """Body-frame ``(vx - R * mean wheel speed, vy, vz)``, shape (N, 3).

    The split-head VPIES leg estimator's label (``rl/split_vpies.py``). For a
    stance wheel that does not slip, ``vx - w R`` is the speed its leg sweeps
    the axle backward, so the label means the same with the wheels locked
    (w = 0: the body velocity) or rolling. Forward rolling is positive on all
    four wheel joints. True values: no noise, no scale.
    """
    asset: Entity = env.scene[wheel_cfg.name]
    vel = asset.data.root_link_lin_vel_b
    roll = asset.data.joint_vel[:, wheel_cfg.joint_ids].mean(dim=-1) * float(wheel_radius)
    return torch.cat([(vel[:, 0] - roll).unsqueeze(-1), vel[:, 1:]], dim=-1)


def wheel_ground_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """1.0 where a wheel touches the ground, else 0.0, shape (N, wheels), in
    the sensor's primary order. The split-head leg estimator's contact label
    (``rl/split_head.py``). True values: no noise, no scale."""
    contact: ContactSensor = env.scene[sensor_name]
    found = contact.data.found
    assert found is not None
    return (found > 0).float()


def base_lin_vel_minus_grounded_wheel_roll(
    env: ManagerBasedRlEnv,
    wheel_cfg: SceneEntityCfg,
    wheel_radius: float,
    sensor_name: str,
) -> torch.Tensor:
    """Body-frame ``(vx - R * w_ground, vy)``, shape (N, 2), where ``w_ground``
    is the mean speed of the wheels on the ground (contacts from
    ``sensor_name``, whose primaries must be in ``wheel_cfg``'s joint order),
    0 when none is.

    The split-head leg estimator's velocity label (``rl/split_head.py``): a
    wheel in the air carries the body nowhere, so unlike
    :func:`base_lin_vel_minus_wheel_roll` its spin is left out. With the wheels
    locked (w = 0) it is the body velocity. True values: no noise, no scale.
    """
    asset: Entity = env.scene[wheel_cfg.name]
    vel = asset.data.root_link_lin_vel_b
    c = wheel_ground_contact(env, sensor_name)
    w = asset.data.joint_vel[:, wheel_cfg.joint_ids]
    w_ground = (c * w).sum(dim=-1) / c.sum(dim=-1).clamp(min=1.0)
    return torch.stack([vel[:, 0] - w_ground * float(wheel_radius), vel[:, 1]], dim=-1)


def base_clearance_deviation(
    env: ManagerBasedRlEnv, command_name: str, height_sensor_name: str
) -> torch.Tensor:
    """Height above terrain minus the base-pose command's nominal height
    (``default_height``), shape (N, 1): the deviation the pose command and
    ``rewards.base_height_command`` are written in. The split-head leg
    estimator's height label. True values: no noise, no scale."""
    nominal = env.command_manager.get_term(command_name).cfg.default_height
    height = env.scene[height_sensor_name].data.heights.mean(dim=1)
    return (height - nominal).unsqueeze(-1)


def terrain_relative_gravity_b(
    env: ManagerBasedRlEnv,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    max_slope_deg: float = 40.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Gravity relative to the local terrain plane, in the base frame, shape
    (N, 3): ``R_base^T (-n)`` with the ground normal ``n`` tilt-clamped to
    ``max_slope_deg`` (a riser or scan edge can't ask for a vertical trunk).
    On flat ground, or with no normal, it is the projected gravity.

    Shared by ``rewards.orientation_command_terrain_relative`` (which
    penalises its x, y against the commanded pitch / roll) and
    :func:`terrain_relative_gravity_xy` (the estimator label), so the two
    can't drift apart.
    """
    import math

    from mjlab.utils.lab_api.math import quat_apply_inverse

    from xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards import _ground_normal

    asset: Entity = env.scene[asset_cfg.name]
    normal = _ground_normal(env, sensor_names) if sensor_names else None
    if normal is None:
        return asset.data.projected_gravity_b
    # Limit the horizontal gradient (same construction as
    # slope_aligned_orientation).
    tan_max = math.tan(math.radians(max_slope_deg))
    nz = normal[:, 2].clamp(min=1e-3)
    grad = normal[:, :2] / nz.unsqueeze(1)
    gmag = torch.norm(grad, dim=1, keepdim=True).clamp(min=1e-6)
    grad = grad * (torch.clamp(gmag, max=tan_max) / gmag)
    clamped = torch.cat([grad, torch.ones_like(nz).unsqueeze(1)], dim=1)
    clamped = clamped / torch.norm(clamped, dim=1, keepdim=True)
    return quat_apply_inverse(asset.data.root_link_quat_w, -clamped)


def terrain_relative_gravity_xy(
    env: ManagerBasedRlEnv,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    max_slope_deg: float = 40.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """x, y of :func:`terrain_relative_gravity_b`, shape (N, 2): sin(pitch)
    and -sin(roll) cos(pitch) relative to the terrain plane, the attitude
    error ``orientation_command_terrain_relative`` charges. The split-head
    leg estimator's pitch / roll label. True values: no noise, no scale."""
    return terrain_relative_gravity_b(env, sensor_names, max_slope_deg, asset_cfg)[:, :2]


def heading_error(
    env: ManagerBasedRlEnv,
    max_err: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Signed ``wrap(ref - yaw)`` (rad), clipped to +-``max_err``, shape (N, 1):
    the error ``rewards.heading_hold`` charges, with its sign. Critic only
    (the robot has no heading reference).

    ``ref`` is ``env._xt_heading_ref``, which ``heading_hold`` writes each
    step. mjlab computes rewards before observations in a step, so this reads
    the reference the reward just used, against the same yaw. Zero where
    there is none yet: before the first reward call, in envs reset this step
    (the reward restarts the reference at the new yaw, error 0), and if
    ``heading_hold`` is missing or has weight 0 (mjlab skips those terms).
    A resample into a fast turn resets the reference one step late (the
    command resamples after the reward). True values: no noise, no scale."""
    asset: Entity = env.scene[asset_cfg.name]
    yaw = asset.data.heading_w
    ref = getattr(env, "_xt_heading_ref", None)
    if ref is None or ref.shape != yaw.shape:
        return torch.zeros(env.num_envs, 1, device=env.device)
    err = torch.atan2(torch.sin(ref - yaw), torch.cos(ref - yaw))
    err = torch.where(env.episode_length_buf == 0, torch.zeros_like(err), err)
    return err.clamp(-max_err, max_err).unsqueeze(-1)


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
