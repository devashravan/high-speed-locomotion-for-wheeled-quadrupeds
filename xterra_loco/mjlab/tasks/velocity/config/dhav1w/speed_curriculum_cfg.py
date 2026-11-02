"""Opt-in tracking speed curriculum for the dhav1w high-speed envs.

``apply_tracking_curriculum(cfg)`` takes a built high-speed env cfg (phase1 or
VPIES) and changes ONLY the speed/terrain curriculum and what it needs; the
obs/action contract, the rest of the rewards and the networks are untouched.
Logic lives in ``xterra_loco/curriculum/tracking.py``.

1. ``speed_levels``: ``speed_from_terrain_level`` -> ``speed_from_tracking``.
   The cap starts at 0.5 m/s and moves 0.25 m/s at a time on at-cap tracking
   (>= 0.8 and <= 5% falls to raise, < 0.6 to lower), within [0.5, 4.0]. It no
   longer reads terrain level. Reverse edge is -min(cap, 1.0).
2. ``terrain_levels``: mjlab's fixed 12 m bar -> ``terrain_levels_progress``
   (progress along the command vs commanded distance).
3. Twist command: ``track_episodes`` (progress metrics, version tags, per-command
   cap) and ``hold_atcap_episode`` (at-cap envs dash straight from standing for
   the whole episode).
4. ``track_lin_vel_x`` / ``track_avg_lin_vel_xy``: same kernels, but
   ``std_max = 0.4 / 0.27 x max(cap the env's current command was drawn under,
   1.0)``. At cap <= 1.0 this equals the base task's 0.4 / 0.27 exactly.
5. ``open_terrain=True`` only: flat 40%, rough to 0.12 m 40%, slopes to 15 deg
   20%, no drop column.
"""

from __future__ import annotations

import copy
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
)

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import (
    speed_from_tracking,
    terrain_levels_progress,
)

# Curriculum constants (see xterra_loco/curriculum/tracking.py for meaning).
SPEED_CURRICULUM_PARAMS = {
    "cap_init": 0.5,
    "cap_min": 0.5,
    "cap_max": 4.0,
    "cap_step": 0.25,
    "reverse_max": 1.0,
    "promote_track": 0.8,
    "demote_track": 0.6,
    "max_fall_rate": 0.05,
    "min_episodes": 200,
    "interval_steps": 0,  # one episode length (700 steps at 14 s / 0.02 s)
    "progress_rate_floor": 3.0,
    "track_std_ratio": 0.4,
}

_REWARD_SWAPS = (
    # term name, per-command-cap function, std_max ratio (base std_max at cap 1.0)
    ("track_lin_vel_x", xr.track_lin_vel_x_cmdcap_exp, 0.4),
    ("track_avg_lin_vel_xy", xr.track_avg_lin_vel_xy_cmdcap_exp, 0.27),
)

_OPEN_SLOPE_TAN = math.tan(math.radians(15.0))


def _open_terrain(generator):
    g = copy.deepcopy(generator)
    g.sub_terrains = {
        "flat": BoxFlatTerrainCfg(proportion=0.40),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.40,
            noise_range=(0.005, 0.12),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, _OPEN_SLOPE_TAN),
            platform_width=3.0,
            horizontal_scale=0.2,
        ),
        "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, _OPEN_SLOPE_TAN),
            platform_width=3.0,
            inverted=True,
            horizontal_scale=0.2,
        ),
    }
    return g


def apply_tracking_curriculum(
    cfg: ManagerBasedRlEnvCfg, play: bool = False, open_terrain: bool = False
) -> ManagerBasedRlEnvCfg:
    if open_terrain:
        assert cfg.scene.terrain is not None
        cfg.scene.terrain.terrain_generator = _open_terrain(
            cfg.scene.terrain.terrain_generator
        )
    if play:
        return cfg  # play has no curriculum; its fixed commands are unchanged

    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    assert not twist.init_velocity_prob, "hold lane rewrites the command after seeding"
    assert twist.rel_atcap_envs > 0.0, "the speed curriculum scores at-cap episodes"
    twist.track_episodes = True
    twist.hold_atcap_episode = True
    cap0 = SPEED_CURRICULUM_PARAMS["cap_init"]
    twist.ranges.lin_vel_x = (-min(cap0, SPEED_CURRICULUM_PARAMS["reverse_max"]), cap0)

    for name, func, ratio in _REWARD_SWAPS:
        term = cfg.rewards[name]
        params = {k: v for k, v in term.params.items() if k != "std_max"}
        params["std_max_ratio"] = ratio
        params["cap_floor"] = 1.0
        term.func = func
        term.params = params
    assert "directional_progress" in cfg.rewards

    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=terrain_levels_progress,
            params={"command_name": "twist"},
        ),
        "speed_levels": CurriculumTermCfg(
            func=speed_from_tracking,
            params={"command_name": "twist", **SPEED_CURRICULUM_PARAMS},
        ),
    }
    return cfg
