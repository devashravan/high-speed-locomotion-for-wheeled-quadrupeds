"""rl_ownfast stage r6b (30 Nov 2026): the r6 env plus two slope columns (agreed plan 17, run 2).

Owner: slope terrain with 15 % of the envs, 20 -> 30 deg with the terrain row, to learn climbing and descending.
Measured on the base first (2 m ramps): 15 - 30 deg at a 2 m/s command pass; a 1 m/s command runs away to 2.1 / 2.7 m/s
on the 25 / 30 deg descent; 10 kg at 30 deg falls; friction 0.5 cannot climb 25 deg (tan 25 = 0.47).

Two sub-terrains are APPENDED after the existing four (their column indices, which the parents captured, stay):
  r6_slope_down  mjlab pyramid, the robot starts on the top platform and descends      XT_R6B_SHARE / 2 of the envs
  r6_slope_up    inverted pyramid, the robot starts on the bottom platform and climbs   XT_R6B_SHARE / 2
Gradient tan(XT_R6B_DEG[0]) -> tan(XT_R6B_DEG[1]) with the row (20 -> 30 deg); the other shares scale by 1 - share.
No dashes on them, command speed capped at XT_R6B_VMAX (2 m/s) by the existing ``terrain_speed_caps``; they are
non-flat tiles, so the trainer treats them as the obstacle class (thigh / knee BC relaxed while moving) and the existing
tracking and overspeed rewards shape climbing and descent braking. Wheel friction of the envs living on these columns
is redrawn in [XT_R6B_MU_LO, 1.5] at startup (below tan(grade) the tile cannot be climbed and only teaches sliding).
"""

from __future__ import annotations

import math
import os
from dataclasses import replace

import torch
from mjlab.envs.mdp.dr.geom import geom_friction
from mjlab.managers import EventTermCfg
from mjlab.terrains.heightfield_terrains import HfPyramidSlopedTerrainCfg

from . import phase4_r6_env_cfg as r6

R6B_SHARE = float(os.environ.get("XT_R6B_SHARE", 0.15))
R6B_DEG = tuple(float(v) for v in os.environ.get("XT_R6B_DEG", "20,30").split(","))
R6B_VMAX = float(os.environ.get("XT_R6B_VMAX", 2.0))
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
    return cfg


def r6b_runner_cfg():
    cfg = r6.r6a_runner_cfg()
    cfg.run_name = "r6b"
    return cfg
