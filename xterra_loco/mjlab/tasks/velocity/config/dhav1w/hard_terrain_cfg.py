"""Opt-in "Hard" terrain for stepping (Batch B), on top of V2.

``apply_hard_terrain(cfg)`` takes a V2 cfg (``apply_v2`` already applied) and
changes the terrain mix plus the rewards that decide whether lifting a leg is
worth it. Observations, actions and the network are unchanged, so a V2
checkpoint warm-starts into the matching ``-V2-Hard`` task.

B1  ``curb_rings`` column (``BoxCurbRingsTerrainCfg``): concentric curbs around
    a clear 3 m spawn platform, 2 -> 12 cm with difficulty, first ring at half
    height, >= 1.2 m between rings. Every heading crosses every ring, so going
    around is impossible (the course eval showed the policy bypasses whatever
    it can).
B2  ``blocks`` column (``BoxScatteredBlocksTerrainCfg``): separated blocks and
    small platforms, >= 1 m apart and clear of the spawn platform, 2 -> 12 cm.
B3  The 2 m drop column goes (not in the PS, and it inflated falls). Mix:
    flat 0.20, random_rough 0.25, slopes 0.125 + 0.125, curb_rings 0.175,
    blocks 0.125. Column order keeps flat first.
B4  ``wheel_air_dwell`` relaxed while stalled (stall_relax 0.8, held 0.5 s):
    lifting a wheel at an obstacle is no longer taxed. Plus
    ``lift_limb_on_face_contact`` (+0.3): pays upward wheel motion only while
    stalled AND pushing a vertical face -- the contact-triggered lift a blind
    robot can learn (CTBC). Small weight, so hopping everywhere does not pay.
B5  Per-column terrain stats (level, falls, progress) in the terrain
    curriculum's log, to spot "stops before the ring" (low progress on
    curb_rings) and falls by terrain type.
Also: flat-only speed decisions need >= 120 episodes instead of 200 (each
bucket only holds ~65 flat at-cap episodes at 1536 envs; decisions were
taking 3-4 checks).
"""

from __future__ import annotations

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.terrains import BoxCurbRingsTerrainCfg, BoxScatteredBlocksTerrainCfg

from .env_cfgs import AXLE_SITES

MIX = {
    "flat": 0.20,
    "random_rough": 0.25,
    "hf_pyramid_slope": 0.125,
    "hf_pyramid_slope_inv": 0.125,
}
CURB_RINGS_SHARE = 0.175
BLOCKS_SHARE = 0.125
OBSTACLE_HEIGHT = (0.02, 0.12)
LIFT_WEIGHT = 0.3
SPEED_MIN_EPISODES = 120


def apply_hard_terrain(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    assert cfg.scene.terrain is not None
    gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    old = gen.sub_terrains
    missing = [k for k in MIX if k not in old]
    assert not missing, f"base terrain lacks {missing}: {list(old)}"
    subs = {}
    for k, share in MIX.items():  # keep the existing configs, flat first
        subs[k] = copy.deepcopy(old[k])
        subs[k].proportion = share
    subs["curb_rings"] = BoxCurbRingsTerrainCfg(proportion=CURB_RINGS_SHARE, height_range=OBSTACLE_HEIGHT)
    subs["blocks"] = BoxScatteredBlocksTerrainCfg(proportion=BLOCKS_SHARE, height_range=OBSTACLE_HEIGHT)
    assert abs(sum(s.proportion for s in subs.values()) - 1.0) < 1e-9
    gen.sub_terrains = subs
    cfg.scene.terrain.terrain_generator = gen
    if play:
        return cfg

    dwell = cfg.rewards["wheel_air_dwell"]
    dwell.params = {**dwell.params, "stall_relax": 0.8, "stall_relax_hold": 0.5,
                    "stall_velocity_threshold": 0.10, "command_threshold": 0.1}
    cfg.rewards["lift_limb_on_face"] = RewardTermCfg(
        func=gpr.lift_limb_on_face_contact,
        weight=LIFT_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
            "command_name": "twist",
        },
    )
    terr = cfg.curriculum["terrain_levels"]
    terr.params = {**terr.params, "per_column": True}
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "min_episodes": SPEED_MIN_EPISODES}
    return cfg
