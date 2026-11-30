"""Phase14 terms: stance geometry, speed-dependent ride height, stacked disturbances.

Measured on ``p13_3500`` (100 m dash, 8 cm uneven, MuJoCo):
* the wheels move in from 0.198 m to 0.157 m off the centre line while running
  (hip ab/adduction ~0.13 rad inward): track 0.40 -> 0.31 m;
* the front thighs sit at ~1.08 rad (0.65 standing), so the front wheels run at
  x = +0.08 m (+0.23 standing): the support polygon's front edge is just ahead of
  the centre of mass, and a curb pitches the trunk into the ground.
The terms below hold the stance open while moving; at zero command the posture
penalties of the earlier phases still pull the robot to ``default_joint_pos``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .domain_randomization import pseudo_inertia_with_zero_frac
from .phase10 import _wheel_force

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# wheel / axle order: FL, FR, RL, RR
_LEFT = (0, 2)
_RIGHT = (1, 3)


def axle_pos_b(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg) -> torch.Tensor:
    """Axle positions in the base frame (origin = root link), [B, 4, 3]."""
    asset = env.scene[site_cfg.name]
    p_w = asset.data.site_pos_w[:, site_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    b, w, _ = p_w.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(b, w, 4)
    return quat_apply_inverse(quat.reshape(-1, 4), p_w.reshape(-1, 3)).view(b, w, 3)


def _moving(env, command_name: str, v0: float, v1: float) -> torch.Tensor:
    """0 below ``v0`` m/s of commanded planar speed, 1 above ``v1``."""
    v = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return ((v - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0)


def stance_width14(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, command_name: str = "twist_target",
                   y_min: float = 0.18, v0: float = 0.3, v1: float = 1.0) -> torch.Tensor:
    """Sum over wheels of how far [m] each axle is inside ``y_min`` of the centre line (standing: 0.198)."""
    y = axle_pos_b(env, site_cfg)[..., 1].abs()
    return _moving(env, command_name, v0, v1) * (y_min - y).clamp(min=0.0).sum(dim=1)


def front_support14(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, sensor_name: str,
                    command_name: str = "twist_target", x_min: float = 0.12, v0: float = 1.0, v1: float = 2.0,
                    contact_force: float = 10.0) -> torch.Tensor:
    """How far [m] the most-forward GROUNDED axle is behind ``x_min`` (support edge ahead of the CoM).

    Standing, the front axles are at x = +0.23. Swing legs do not count, so the stance stroke
    still sweeps a grounded front wheel back; only a support polygon that ends at the CoM pays.
    """
    x = axle_pos_b(env, site_cfg)[..., 0]
    grounded = _wheel_force(env, sensor_name) > contact_force
    lead = torch.where(grounded, x, torch.full_like(x, -10.0)).max(dim=1).values
    any_down = grounded.any(dim=1)
    deficit = (x_min - lead).clamp(min=0.0) * any_down.float()
    return _moving(env, command_name, v0, v1) * deficit


def leg_clearance14(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, command_name: str = "twist_target",
                    d_min: float = 0.35, v0: float = 0.3, v1: float = 1.0) -> torch.Tensor:
    """Front-to-rear axle gap [m] below ``d_min`` on each side (standing: 0.54): front stroke meeting rear swing."""
    x = axle_pos_b(env, site_cfg)[..., 0]
    gap_l = x[:, _LEFT[0]] - x[:, _LEFT[1]]
    gap_r = x[:, _RIGHT[0]] - x[:, _RIGHT[1]]
    short = (d_min - gap_l).clamp(min=0.0) + (d_min - gap_r).clamp(min=0.0)
    return _moving(env, command_name, v0, v1) * short


def ride_height14(env: "ManagerBasedRlEnv", pose_command: str = "base_pose", twist_command: str = "twist_target",
                  height_sensor_name: str = "base_clearance", drop: float = 0.06, v0: float = 3.0,
                  v1: float = 6.0, max_error: float = 0.3) -> torch.Tensor:
    """Squared ride-height error against a target that drops with commanded speed.

    target = nominal + pose command - drop * ramp(|v_x|, v0 -> v1): 0.44 m up to 3 m/s, 0.38 m
    from 6 m/s (lower CoM, longer stroke). At zero command it is the calibrated standing height.
    Upright-gated like ``base_height_command``.
    """
    term = env.command_manager.get_term(pose_command)
    nominal = term.cfg.default_height
    vx = env.command_manager.get_command(twist_command)[:, 0].abs()
    ramp = ((vx - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0)
    target = nominal + env.command_manager.get_command(pose_command)[:, 0] - drop * ramp
    height = env.scene[height_sensor_name].data.heights.mean(dim=1)
    err = (height - target).clamp(-max_error, max_error)
    asset = env.scene["robot"]
    upright = (-asset.data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    return err.square() * upright


def ride_height_error14(env: "ManagerBasedRlEnv", **kw) -> torch.Tensor:
    """Signed version of ``ride_height14`` for logging (weight 0)."""
    return ride_height14(env, **kw).sqrt()


def stacked_payload14(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, prob: float = 0.15,
                      alpha_range: tuple[float, float] = (0.30, 0.43), xy: tuple[float, float] = (0.05, 0.07),
                      z_range: tuple[float, float] = (0.10, 0.14),
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",))) -> None:
    """Reset event: ``prob`` of the resetting robots get the sweep's stacked case on top of the
    usual randomization: a heavy payload with its CoM in a corner (+-5-7 cm in x AND y, +10-14 cm
    up). The pushes, friction and actuator randomization of the other events still apply, so these
    episodes are the 'H' group of the sweep. Runs after ``base_inertia`` and overrides it.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    sel = env_ids[torch.rand(env_ids.numel(), device=env_ids.device) < prob]
    if sel.numel() == 0:
        return
    corner = torch.randint(0, 4, (sel.numel(),), device=sel.device)   # which corner the CoM goes to
    for q in range(4):
        part = sel[corner == q]
        if part.numel() == 0:
            continue
        sx, sy = (1.0 if q & 1 else -1.0), (1.0 if q & 2 else -1.0)
        t1 = tuple(sorted((sx * xy[0], sx * xy[1])))
        t2 = tuple(sorted((sy * xy[0], sy * xy[1])))
        pseudo_inertia_with_zero_frac(env, part, alpha_range=alpha_range, t1_range=t1, t2_range=t2,
                                      t3_range=z_range, zero_frac=0.0, asset_cfg=asset_cfg)
