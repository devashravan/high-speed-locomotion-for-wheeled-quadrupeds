"""rl_ownfast stage r6b (30 Nov 2026): the r6 env plus two slope columns (agreed plan 17, run 2).

Owner: slope terrain with 15 % of the envs, 20 -> 30 deg with the terrain row, to learn climbing and descending.
Measured on the base first (2 m ramps): 15 - 30 deg at a 2 m/s command pass; a 1 m/s command runs away to 2.1 / 2.7 m/s
on the 25 / 30 deg descent; 10 kg at 30 deg falls; friction 0.5 cannot climb 25 deg (tan 25 = 0.47).

Two sub-terrains are APPENDED after the existing four (their column indices, which the parents captured, stay):
  r6_slope_down  mjlab pyramid, the robot starts on the top platform and descends      XT_R6B_SHARE / 2 of the envs
  r6_slope_up    inverted pyramid, the robot starts on the bottom platform and climbs   XT_R6B_SHARE / 2
Gradient tan(XT_R6B_DEG[0]) -> tan(XT_R6B_DEG[1]) with the row (20 -> 30 deg); the other shares scale by 1 - share.
No dashes on them. Codex review (30 Nov): random headings and lateral / yaw commands would spend the slope samples on
cross-grade travel, so on these columns every episode starts heading along one of the four axes of the pyramid (the
fall line through the platform) and a moving command is straight: vx U(XT_R6B_VX), vy = wz = 0 (the standing draws
stay, so stops and restarts on the grade are practised). ``terrain_speed_caps`` holds XT_R6B_VMAX as a second guard.
They are non-flat tiles, so the trainer treats them as the obstacle class; rl/r6b_bc.py scales the BC weight of
moving slope rows by XT_R6B_BC so PPO can change contact and pitch behaviour there. Wheel friction of the envs living on these columns
is redrawn in [XT_R6B_MU_LO, 1.5] at startup (below tan(grade) the tile cannot be climbed and only teaches sliding).

Probe of r6a2 @70 on these tiles (2048 envs, 30 s, no training): failures 14.7 (down) / 14.1 (up) per 1000 env-seconds
against 4.4 - 6.0 on the other tiles, mostly ``fell_over``; on the descent 36 % of the moving steps run more than
0.5 m/s above the command. Time series (30 deg, 1 m/s command): the wheels are off the ground about 70 % of the descent
and the wheel target itself rises to 1.5 - 2.1 m/s; a wheel overspeed brake on the wrapped policy changed nothing
(scripts/rl_ownfast/wbrake_wrap.py). So the descent has to be learned: ``r6b_over`` penalises planar speed above the
command on the slope envs with D2's overspeed shape (free band 0.3 m/s, scale 0.5, weight XT_R6B_VX = tuple(float(v) for v in os.environ.get("XT_R6B_VX", "1.0,2.0").split(","))
R6B_W_OVER = 2);
the inherited ``wheel_air_dwell`` and tracking terms already act there.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace

import torch
from mjlab.envs.mdp.dr.geom import geom_friction
from mjlab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.terrains.heightfield_terrains import HfPyramidSlopedTerrainCfg

from . import phase4_r6_env_cfg as r6

R6B_SHARE = float(os.environ.get("XT_R6B_SHARE", 0.15))
R6B_DEG = tuple(float(v) for v in os.environ.get("XT_R6B_DEG", "20,30").split(","))
R6B_VMAX = float(os.environ.get("XT_R6B_VMAX", 2.0))
R6B_VX = tuple(float(v) for v in os.environ.get("XT_R6B_VX", "1.0,2.0").split(","))
R6B_W_OVER = float(os.environ.get("XT_R6B_W_OVER", 2.0))
R6B_MU_LO = float(os.environ.get("XT_R6B_MU_LO", 0.75))
SLOPES = ("r6_slope_down", "r6_slope_up")


def _slope_envs(env) -> torch.Tensor:
    """Bool [N]: envs whose terrain column is one of the slope columns (fixed for the run)."""
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    cols = torch.tensor([names.index(n) for n in SLOPES], device=env.device)
    return torch.isin(env.scene.terrain.terrain_types.to(env.device), cols)


def _r6b_slope_friction(env, env_ids, asset_cfg, ranges):
    """Startup, after ``foot_friction``: wheel friction of the slope-column envs redrawn in ``ranges``."""
    ids = _slope_envs(env).nonzero().squeeze(1)
    env._xt_r6b_slope = ids
    if ids.numel():
        geom_friction(env, ids, ranges=ranges, asset_cfg=asset_cfg, operation="abs", shared_random=True)


def _mask(env) -> torch.Tensor:
    sl = env.__dict__.get("_xt_r6b_mask")
    if sl is None:
        sl = env._xt_r6b_mask = _slope_envs(env)
    return sl


def _r6b_align(env, env_ids):
    """Reset, after ``reset_base``: slope envs face along one of the four pyramid axes (yaw = k * 90 deg)."""
    from mjlab.utils.lab_api.math import quat_from_euler_xyz
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids[_mask(env)[env_ids]]
    if ids.numel() == 0:
        return
    robot = env.scene["robot"]
    yaw = torch.randint(0, 4, (ids.numel(),), device=env.device).float() * (math.pi / 2)
    z = torch.zeros_like(yaw)
    # the platform centre (the pose reset_base wrote may not be in ``data`` yet, so it is rebuilt from the origin)
    pos = robot.data.default_root_state[ids, :3] + env.scene.env_origins[ids]
    robot.write_root_link_pose_to_sim(torch.cat((pos, quat_from_euler_xyz(z, z, yaw)), dim=1), env_ids=ids)


def _r6b_feat_term(env):
    """Every policy step: extras["r6b_slope"] [N] = 1 on the slope envs (fixed per env). Terminates nothing."""
    env.extras["r6b_slope"] = _mask(env).float()
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _r6b_cmd_cfg(base):
    from dataclasses import dataclass

    @dataclass(kw_only=True)
    class R6bCommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class R6bCommand(cls):
                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)
                    if env_ids.numel() == 0:
                        return
                    dev = self.device
                    ids = env_ids[_mask(self._env)[env_ids] & ~self.is_standing_env[env_ids]]
                    m = ids.numel()
                    if m == 0:
                        return
                    hold = self.time_left[ids].clone()
                    self._r1_set(ids, r6.q._u(m, R6B_VX[0], R6B_VX[1], dev), torch.zeros(m, device=dev), hold, 0)

            cmd.__class__ = R6bCommand
            return cmd

    return R6bCommandCfg


def _r6b_over(env):
    """Slope envs: squared excess of the planar speed over the commanded planar speed (0.3 m/s free, 0.5 m/s scale)."""
    sl = _mask(env)
    v = env.scene["robot"].data.root_link_lin_vel_b[:, :2].norm(dim=1)
    c = env.command_manager.get_command("twist")[:, :2].norm(dim=1)
    ex = ((v - c - 0.3) / 0.5).clamp(0.0, 3.0)
    acc = env.__dict__.setdefault("_xt_r6b_acc", torch.zeros(3, device=env.device))
    acc += torch.stack((sl.float().sum(), (sl & (ex > 0)).float().sum(), torch.where(sl, v - c, torch.zeros_like(v)).sum()))
    return torch.where(sl, ex.square(), torch.zeros_like(ex))


def _r6b_stats(env, env_ids):
    out = r6._r6_stats(env, env_ids)
    acc = getattr(env, "_xt_r6b_acc", None)
    if acc is not None and float(acc[0]) > 0:
        out["r6b_over_share"] = float(acc[1] / acc[0])
        out["r6b_speed_minus_cmd"] = float(acc[2] / acc[0])
        acc.zero_()
    sl = getattr(env, "_xt_r6b_mask", None)
    if sl is not None and bool(sl.any()):
        out["r6b_slope_level"] = float(env.scene.terrain.terrain_levels.to(env.device)[sl].float().mean())
    return out


def r6b_env_cfg(play: bool = False):
    cfg = r6.r6_env_cfg(play)
    if play:
        return cfg
    gen = cfg.scene.terrain.terrain_generator
    assert not any(n in gen.sub_terrains for n in SLOPES) and 0.0 < R6B_SHARE < 0.5
    subs = {n: replace(s, proportion=s.proportion * (1.0 - R6B_SHARE)) for n, s in gen.sub_terrains.items()}
    grad = (math.tan(math.radians(R6B_DEG[0])), math.tan(math.radians(R6B_DEG[1])))
    for name, inv in zip(SLOPES, (False, True)):
        subs[name] = HfPyramidSlopedTerrainCfg(proportion=R6B_SHARE / 2, slope_range=grad, platform_width=3.0,
                                               inverted=inv, horizontal_scale=0.2, vertical_scale=0.005)
    gen.sub_terrains = subs
    gen.num_cols = len(subs)
    tw = cfg.commands["twist"]
    assert tuple(tw.dash_terrains) == tuple(n for n in subs if n not in SLOPES), tw.dash_terrains
    tw.dash_terrains = tuple(subs)
    tw.dash_frac_by_terrain = {**tw.dash_frac_by_terrain, **{n: 0.0 for n in SLOPES}}
    tw.terrain_speed_caps = {**tw.terrain_speed_caps, **{n: R6B_VMAX for n in SLOPES}}
    fr = cfg.events["foot_friction"]
    cfg.events["r6b_slope_friction"] = EventTermCfg(
        func=_r6b_slope_friction, mode="startup", params={"asset_cfg": fr.params["asset_cfg"], "ranges": (R6B_MU_LO, 1.5)})
    cfg.commands["twist"] = _r6b_cmd_cfg(tw)(**vars(tw))
    cfg.events["r6b_align"] = EventTermCfg(func=_r6b_align, mode="reset")
    cfg.terminations["r6b_slope"] = TerminationTermCfg(func=_r6b_feat_term)
    if R6B_W_OVER > 0.0:
        cfg.rewards["r6b_over"] = RewardTermCfg(func=_r6b_over, weight=-R6B_W_OVER)
    from mjlab.managers import CurriculumTermCfg
    cfg.curriculum.pop("r2_stats", None)
    cfg.curriculum["r2_stats"] = CurriculumTermCfg(func=_r6b_stats)
    return cfg


def r6b_runner_cfg():
    cfg = r6.r6a_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r6b_bc:R6bBCPPO"
    cfg.run_name = "r6b"
    return cfg
