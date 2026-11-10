"""Obstacle crossing at speed: impact-gated wheel lift, face-contact metrics and
a level-gated speed cap for the obstacle columns (``highspeed_stride_stability3``).

``lift_limb_on_face_impact`` (reward, class term)
    :func:`.go2_parity_rewards.lift_limb_on_face_contact` with a different
    "stalled" test. The old bar ``proj < clip(frac |cmd|, min, max)`` needed a
    ceiling (1.5 m/s) because without it every ACCELERATION from a fresh fast
    command looked like a stall. Here the bar has no ceiling,

        deficit = |cmd| - proj > deficit_frac * |cmd|,

    and the acceleration case is removed directly: the robot must also NOT be
    gaining speed (filtered forward acceleration below ``accel_max``). A wheel
    that hits a face is slowing down (impact) or held (stuck): both pay. A
    robot speeding up from a fresh command does not. The face-contact gate
    (horizontal force > threshold and > vertical) keeps it off flat ground.

``face_contact`` / ``face_speed_deficit`` (metrics)
    Per-episode mean of "any wheel pressing a vertical face" and of the
    relative speed deficit ``(|cmd| - proj) / |cmd|`` on those steps (0
    elsewhere). Their ratio is the mean deficit AT face contacts, which
    calibrates ``deficit_frac`` from data instead of a guess.

``obstacle_speed_cap_from_levels`` (curriculum)
    Raises the ``terrain_speed_caps`` entry of the obstacle columns (curb
    rings, blocks) in steps while those columns hold their terrain level, and
    lowers it when they lose it. A fall-rate gate would fight the terrain
    curriculum, which always pushes rows up until falls appear; the level is
    the direct skill measure. Row ``L`` of 20 is ~``2 + 18 L / 20`` cm on
    those columns, so the default bar (level 7, ~8.3 cm) means "keep crossing
    obstacles about as tall as the 8.6 cm wheel radius while the speed rises".
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg


def _cmd_and_progress(env: "ManagerBasedRlEnv", asset, command_name: str):
    """(|cmd_xy|, forward speed projected on the command direction)."""
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)
    cmd_dir = cmd_xy / cmd_norm.clamp(min=1e-3).unsqueeze(1)
    proj = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * cmd_dir, dim=1)
    return cmd_norm, proj


def _face_contact(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    horizontal_force_threshold: float,
    horizontal_ratio: float,
) -> torch.Tensor:
    """[B, N] bool: contact force on that wheel is horizontal-dominant (a face)."""
    f = env.scene[sensor_name].data.force  # [B, N, 3] world
    assert f is not None
    f_horiz = torch.norm(f[..., :2], dim=-1)
    f_vert = torch.abs(f[..., 2])
    return (f_horiz > horizontal_force_threshold) & (f_horiz > horizontal_ratio * f_vert)


class lift_limb_on_face_impact:
    """Upward wheel motion at a vertical face while the robot is losing or has
    lost speed against it (see the module docstring).

    Params: ``deficit_frac`` (speed lost, as a fraction of |cmd|),
    ``accel_max`` [m/s^2] (filtered forward acceleration must be below it),
    ``accel_tau`` [s] (low-pass on the acceleration estimate; the stride
    gait's within-step speed ripple is not an impact), ``command_threshold``,
    the face-contact thresholds and ``max_lift_rate`` as in
    ``lift_limb_on_face_contact``.
    """

    def __init__(self, cfg: "RewardTermCfg", env: "ManagerBasedRlEnv"):
        del cfg
        n = env.num_envs
        self.prev_v = torch.zeros(n, device=env.device)
        self.acc = torch.zeros(n, device=env.device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=env.device)
        self.dt = float(env.step_dt)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.prev_v[ids] = 0.0
        self.acc[ids] = 0.0
        self.fresh[ids] = True

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        sensor_name: str,
        asset_cfg: SceneEntityCfg,
        command_name: str,
        deficit_frac: float = 0.4,
        accel_max: float = 0.5,
        accel_tau: float = 0.1,
        command_threshold: float = 0.3,
        horizontal_force_threshold: float = 10.0,
        horizontal_ratio: float = 1.0,
        max_lift_rate: float = 0.5,
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        cmd_norm, proj = _cmd_and_progress(env, asset, command_name)
        raw_acc = torch.where(self.fresh, torch.zeros_like(proj), (proj - self.prev_v) / self.dt)
        alpha = self.dt / (float(accel_tau) + self.dt)
        self.acc = self.acc + alpha * (raw_acc - self.acc)
        self.prev_v = proj.detach().clone()
        self.fresh = torch.zeros_like(self.fresh)

        losing = (cmd_norm > command_threshold) & (
            cmd_norm - proj > float(deficit_frac) * cmd_norm
        ) & (self.acc < float(accel_max))
        face = _face_contact(env, sensor_name, horizontal_force_threshold, horizontal_ratio)
        limb_vel_z = (
            asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]
            - asset.data.root_link_lin_vel_w[:, 2:3]
        )
        lift = torch.clamp(limb_vel_z, min=0.0, max=max_lift_rate)
        return torch.sum((face & losing.unsqueeze(1)).float() * lift, dim=1)


def face_contact(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    horizontal_force_threshold: float = 10.0,
    horizontal_ratio: float = 1.0,
) -> torch.Tensor:
    """1 while any wheel presses a vertical face (log only)."""
    return _face_contact(env, sensor_name, horizontal_force_threshold, horizontal_ratio).any(dim=1).float()


def face_speed_deficit(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    sensor_name: str = "wheels_ground_contact",
    asset_name: str = "robot",
    command_threshold: float = 0.3,
    horizontal_force_threshold: float = 10.0,
    horizontal_ratio: float = 1.0,
) -> torch.Tensor:
    """(|cmd| - proj) / |cmd| on face-contact steps with a moving command, else 0
    (log only). Divide its episode mean by ``face_contact``'s for the mean
    deficit at a face."""
    cmd_norm, proj = _cmd_and_progress(env, env.scene[asset_name], command_name)
    rel = torch.clamp((cmd_norm - proj) / cmd_norm.clamp(min=1e-3), -1.0, 1.0)
    face = _face_contact(env, sensor_name, horizontal_force_threshold, horizontal_ratio).any(dim=1)
    return rel * (face & (cmd_norm > command_threshold)).float()


def obstacle_speed_cap_from_levels(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    columns: tuple[str, ...] = ("curb_rings", "blocks"),
    cap_start: float = 3.0,
    cap_max: float = 4.5,
    step: float = 0.25,
    level_up: float = 7.0,
    level_down: float = 5.0,
    cooldown_steps: int = 2400,
) -> dict[str, torch.Tensor]:
    """Level-gated ``||cmd_xy||`` cap for ``columns`` (see the module docstring).

    Every call writes the current cap into the twist term's per-column cap
    table (built from ``terrain_speed_caps``), so new commands on those columns
    use it. Once per ``cooldown_steps`` env steps (2400 = 100 iterations of 24
    steps): raise by ``step`` while the columns' mean terrain level is
    >= ``level_up``, lower by ``step`` (not below ``cap_start``) when it is
    < ``level_down``. State lives on ``env._xt_obs_cap*``.
    """
    del env_ids
    term = env.command_manager.get_term(command_name)
    terrain = getattr(env.scene, "terrain", None)
    table = term._terrain_cap_table() if term is not None else None
    gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if table is None or gen is None or getattr(terrain, "terrain_types", None) is None:
        return {}
    names = list(gen.sub_terrains.keys())
    col_ids = [names.index(c) for c in columns if c in names]
    if not col_ids:
        return {}

    if not hasattr(env, "_xt_obs_cap"):
        env._xt_obs_cap = float(cap_start)
        env._xt_obs_cap_last_change = int(env.common_step_counter)

    types = terrain.terrain_types
    levels = terrain.terrain_levels.float()
    mask = torch.zeros_like(types, dtype=torch.bool)
    out: dict[str, torch.Tensor] = {}
    for c in col_ids:
        m = types == c
        mask |= m
        if bool(m.any()):
            out[f"level/{names[c]}"] = levels[m].mean()
    lvl = float(levels[mask].mean()) if bool(mask.any()) else 0.0

    if env.common_step_counter - env._xt_obs_cap_last_change >= cooldown_steps:
        cap = env._xt_obs_cap
        if lvl >= level_up:
            cap = min(cap + step, cap_max)
        elif lvl < level_down:
            cap = max(cap - step, cap_start)
        if cap != env._xt_obs_cap:
            env._xt_obs_cap = cap
            env._xt_obs_cap_last_change = int(env.common_step_counter)

    for c in col_ids:
        table[c, 0] = env._xt_obs_cap
    out["cap"] = torch.tensor(env._xt_obs_cap)
    out["level_mean"] = torch.tensor(lvl)
    return out
