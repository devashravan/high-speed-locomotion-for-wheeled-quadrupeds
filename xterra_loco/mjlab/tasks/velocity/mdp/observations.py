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


def cat_constraint_delta(
    env: "ManagerBasedRlEnv",
    p_max: float = 0.05,
    mor_tol: float = 0.3,
    calf_u0: float = 0.9,
    calf_stop_margin: float = 0.02,
    tilt_deg: float = 35.0,
    tilt_band_deg: float = 20.0,
    hip_tuck_limit: float = 0.3,
    hip_tuck_band: float = 0.15,
    use_mor: bool = True,
    use_calf_speed: bool = True,
    use_wheel_gap: bool = False,
    wheel_radius: float = 0.086,
    wheel_gap_margin: float = 0.03,
    wheel_gap_lookahead: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``[B, 1]`` termination probability of Constraints-as-Terminations (CaT,
    Chane-Sane et al., 2024): ``delta = p_max * clip(max_i c_i, 0, 1)`` over
    normalised constraint violations ``c_i``:

    * motor operating region: largest PD torque demand outside the leg motor's
      torque-speed region, as a fraction of stall torque, over ``mor_tol``;
    * calf speed: ``(|qd| / w_nl - calf_u0) / (1 - calf_u0)``;
    * calf extension stop: depth past ``q_max - calf_stop_margin`` over
      ``calf_stop_margin``;
    * tilt: ``(max(|roll|, |pitch|) - tilt_deg) / tilt_band_deg``;
    * hip tuck: inward hip angle past ``hip_tuck_limit`` over ``hip_tuck_band``;
    * wheel gap (``use_wheel_gap``, off by default): for every pair of wheels,
      the centre distance predicted ``wheel_gap_lookahead`` seconds ahead
      (``d + min(dd/dt, 0) * lookahead``, so an action latency of that size
      cannot close it unseen) inside ``2 wheel_radius + wheel_gap_margin``, over
      ``wheel_gap_margin`` (1 = rims touching).

    Privileged and training-only: it goes in its own observation group, which
    neither the actor nor the critic reads; ``rl/cat_ppo.py`` takes it from the
    rollout observations. Joint order assumed FL, FR, RL, RR x (hip, thigh,
    calf, wheel) by name lookup."""
    import math

    asset: Entity = env.scene[asset_cfg.name]
    names = list(asset.joint_names)
    legs = ("FL", "FR", "RL", "RR")
    calf = [names.index(f"{l}_calf_joint") for l in legs]
    hip = [names.index(f"{l}_hip_joint") for l in legs]
    q = asset.data.joint_pos
    qd = asset.data.joint_vel
    c = []
    # MOR excess over the leg motors (same law as rewards.motor_operating_region).
    worst = torch.zeros(env.num_envs, device=env.device)
    for a in asset.actuators:
        sat = getattr(a, "saturation_effort", None)
        vnl = getattr(a, "velocity_limit_motor", None)
        if sat is None or vnl is None or a.cfg.velocity_limit > 40.0:  # skip wheels
            continue
        ids = a.target_ids
        tau = a.stiffness * (asset.data.joint_pos_target[:, ids] - q[:, ids])
        tau = tau + a.damping * (asset.data.joint_vel_target[:, ids] - qd[:, ids])
        v = qd[:, ids]
        top = torch.clamp(sat * (1.0 - v / vnl), max=a.force_limit)
        bot = torch.clamp(sat * (-1.0 - v / vnl), min=-a.force_limit)
        ex = (torch.clamp(tau - top, min=0.0) + torch.clamp(bot - tau, min=0.0)) / sat
        worst = torch.maximum(worst, ex.max(dim=1).values)
    if use_mor:  # off: a hard launch must not cost the run's future (stall band, CHANGES §9)
        c.append(worst / mor_tol)
    vnl_calf = None
    for a in asset.actuators:
        vl = getattr(a, "velocity_limit_motor", None)
        if vl is not None and calf[0] in list(a.target_ids):
            vnl_calf = vl[:, [list(a.target_ids).index(j) for j in calf]]
    if vnl_calf is not None and use_calf_speed:
        u = qd[:, calf].abs() / vnl_calf
        c.append(((u - calf_u0) / (1.0 - calf_u0)).max(dim=1).values)
    qmax = asset.data.joint_pos_limits[:, calf, 1]
    c.append(((q[:, calf] - (qmax - calf_stop_margin)) / calf_stop_margin).max(dim=1).values)
    g = asset.data.projected_gravity_b
    roll = torch.atan2(g[:, 1].abs(), -g[:, 2])
    pitch = torch.asin(torch.clamp(g[:, 0].abs(), max=1.0))
    c.append((torch.maximum(roll, pitch) - math.radians(tilt_deg)) / math.radians(tilt_band_deg))
    inward = q[:, hip] * q.new_tensor((-1.0, 1.0, -1.0, 1.0))
    c.append(((inward - hip_tuck_limit) / hip_tuck_band).max(dim=1).values)
    if use_wheel_gap:
        bodies = list(asset.body_names)
        wid = [bodies.index(f"{l}_wheel") for l in legs]
        p = asset.data.body_link_pos_w[:, wid]                      # [B, 4, 3]
        v = asset.data.body_link_lin_vel_w[:, wid]
        iu = torch.triu_indices(4, 4, offset=1, device=p.device)
        dp = p[:, iu[0]] - p[:, iu[1]]                              # [B, 6, 3]
        dv = v[:, iu[0]] - v[:, iu[1]]
        d = dp.norm(dim=-1).clamp(min=1e-6)
        closing = torch.clamp((dp * dv).sum(dim=-1) / d, max=0.0)  # dd/dt when closing
        d_pred = d + closing * wheel_gap_lookahead
        lim = 2.0 * wheel_radius + wheel_gap_margin
        c.append(((lim - d_pred) / wheel_gap_margin).max(dim=1).values)
    viol = torch.stack(c, dim=1).max(dim=1).values
    return (p_max * torch.clamp(viol, min=0.0, max=1.0)).unsqueeze(1)


def anchor_mask(
    env: "ManagerBasedRlEnv",
    lane_fracs: tuple[float, ...],
    lanes: tuple[int, ...] = (0,),
    command_name: str = "twist",
    v_min: float = 4.0,
    columns: tuple[str, ...] = ("flat",),
) -> torch.Tensor:
    """``[B, 1]`` 1.0 where the Robust7.7 anchor applies (``rl/anchor_ppo.py``):
    an env of the speed lane(s) (``domain_randomization.lane_index``), spawned
    on one of ``columns``, with a forward STICK of at least ``v_min``: the fast
    flat dash the warm-start policy already does well. Read by no network."""
    from .domain_randomization import lane_index

    lane = lane_index(env, lane_fracs)
    m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for k in lanes:
        m |= lane == int(k)
    m &= env.command_manager.get_command(command_name)[:, 0] >= float(v_min)
    terrain = getattr(env.scene, "terrain", None)
    gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
    if columns and terrain is not None and gen is not None and gen.curriculum:
        names = list(gen.sub_terrains.keys())
        col = torch.zeros_like(m)
        for c in columns:
            col |= terrain.terrain_types == names.index(c)
        m &= col
    return m.float().unsqueeze(-1)


# --------------------------------------------------------------------------
# Estimator-probe labels (privileged; recorded by
# scripts/mjlab/estimator_probe_record.py, read by no network).
# --------------------------------------------------------------------------


def payload_label(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """``[B, 4]`` true payload: added mass (kg) and the WHOLE robot's COM shift
    (m, base frame x / y / z) that :func:`payload_whole_body_com` placed.

    Read from ``env._xt_payload_kg`` / ``env._xt_payload_shift``, which that
    event writes; zeros until it has run (or if the env has no such event).
    """
    kg = getattr(env, "_xt_payload_kg", None)
    shift = getattr(env, "_xt_payload_shift", None)
    if kg is None or shift is None:
        return torch.zeros(env.num_envs, 4, device=env.device)
    return torch.cat((kg.unsqueeze(-1), shift), dim=-1)


def wheel_clearance_label(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "foot_terrain_patch",
    wheel_radius: float = 0.086,
    max_clearance: float = 0.5,
) -> torch.Tensor:
    """``[B, F]`` height of each wheel's rim above the ground under its axle
    (m): the centre-cell clearance of a per-axle ``TerrainHeightSensor``
    (``reduction="none"``, frames FL / FR / RL / RR) minus the wheel radius.
    About 0 in stance, positive in swing. Ray misses read ``max_clearance``;
    the value is clipped to ``[-wheel_radius, max_clearance]``."""
    sensor = env.scene[sensor_name]
    heights = sensor.data.heights                         # [B, F, P] frame_z - hit_z
    centre = heights.shape[-1] // 2
    clr = heights[:, :, centre] - wheel_radius
    miss = (sensor.data.distances < 0).view_as(heights)[:, :, centre]
    clr = torch.where(miss, torch.full_like(clr, max_clearance), clr)
    return clr.clamp(min=-wheel_radius, max=max_clearance)


def terrain_plane_label(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``[B, 3]`` the ground under the robot as a plane, from a body-attached
    ``RayCastSensor``: least-squares fit ``z = a + sx·x + sy·y`` over the hit
    points in the robot's yaw frame (x forward, y left). Returns
    ``[sx, sy, roughness]``: forward and leftward ground slope (dz/dx, dz/dy;
    positive = ground rising ahead / to the left) and the RMS residual (m),
    which is large on steps, curbs, blocks and rough ground. Missed rays are
    left out of the fit."""
    sensor = env.scene[sensor_name]
    data = sensor.data
    asset: Entity = env.scene[asset_cfg.name]
    hit = data.hit_pos_w                                    # [B, N, 3]
    w = (data.distances >= 0).float()                       # [B, N]
    rel = hit - asset.data.root_link_pos_w.unsqueeze(1)
    q = asset.data.root_link_quat_w                         # (w, x, y, z)
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                      1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    x = c * rel[..., 0] + s * rel[..., 1]
    y = -s * rel[..., 0] + c * rel[..., 1]
    z = rel[..., 2]
    A = torch.stack((torch.ones_like(x), x, y), dim=-1)     # [B, N, 3]
    Aw = A * w.unsqueeze(-1)
    ata = Aw.transpose(1, 2) @ A + 1e-6 * torch.eye(3, device=A.device)
    atz = (Aw * z.unsqueeze(-1)).sum(dim=1)                 # [B, 3]
    coef = torch.linalg.solve(ata, atz)                     # [B, 3]
    res = z - (A * coef.unsqueeze(1)).sum(dim=-1)
    rough = torch.sqrt((w * res * res).sum(dim=1) / w.sum(dim=1).clamp(min=1.0))
    return torch.stack((coef[:, 1], coef[:, 2], rough), dim=-1)


def payload_estimator_label(
    env: "ManagerBasedRlEnv",
    mass_norm: float = 10.0,
    com_norm: float = 0.07,
) -> torch.Tensor:
    """``[B, 3]`` payload-head training label: added mass / ``mass_norm`` and
    the whole robot's COM shift x / y (base frame) / ``com_norm``, i.e. about
    [0, 1] and [-1, 1] at the problem statement's 10 kg and +-7 cm. COM z is
    left out: the estimator probe (repo ``docs/doc.md`` section 60) could not
    recover it from the actor's inputs. Same source as :func:`payload_label`."""
    p = payload_label(env)
    return torch.stack((p[:, 0] / mass_norm, p[:, 1] / com_norm, p[:, 2] / com_norm), dim=-1)
