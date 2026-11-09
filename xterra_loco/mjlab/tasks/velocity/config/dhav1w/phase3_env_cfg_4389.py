"""dhav1w team 4389 ladder, Phase 3: lifting the legs over curbs and blocks.

Builds on :func:`.phase2_env_cfg_4389.dhav1w_phase2_4389_env_cfg` (DR and
pushes stay on). Actor, critic and label groups are untouched, so this phase
warm-starts from a Phase 2 checkpoint; the critic already sees ``height_scan``.
The stepping terms are soumil's Phase3 Stage 3 set (``new_env_cfg.py``), which
climbed 20 steps of 8 and 10 cm with and without 10 kg.

Why boxes: the ``obstacles`` column is a heightfield, and MuJoCo joins
heightfield samples with straight lines, so with 0.2 m cells every block edge
is a ramp one cell wide (37 deg for 15 cm). The wheel rolls or is pushed up it,
and the riser flag (horizontal force > 1.5 x vertical) never fires. The PS's
~10 cm obstacles are box geoms in MuJoCo: vertical faces.

Terrain
  - A ``blocks`` column (``BoxScatteredBlocksTerrainCfg``), appended last so
    the other column ids keep their meaning: separate box blocks with vertical
    faces, 0.4-1.2 m sides, at least 1 m of flat ground between them. Height
    5 -> 12 cm by row, each block U[0.6, 1] x that (row 0: 3-5 cm, rollable;
    top row: 7-12 cm, must be stepped), 40 -> 90 blocks in the central
    24 x 24 m of the 100 m tile (a 10 s episode at 1 m/s reaches ~10 m), since
    every block is a box geom.
  - An ``obstacles`` column before ``blocks``: sharp-edged heightfield blocks
    and pits, 0 -> 15 cm by row, 0.3-1.0 m wide, 150 per 24 m (the density of
    new_env_cfg's), 3 m clear spawn platform; ceiling 0.6 x target. A
    heightfield, not boxes: that density in boxes would be ~2600 geoms per
    tile in every env's broadphase.
  - Proportions flat 0.3, uneven 0.25, obstacles 0.25, blocks 0.2.
Commands (blocks column, training)
  - Forward ceiling 1.0 m/s (the column curriculum), ||cmd_xy|| <= 1.0 m/s.
Curriculum
  - Blocks rows promote at 70 % of the commanded displacement (90 %
    elsewhere): each block costs a stall and a step.
Rewards (on top of Phase 1's), keyed on a per-wheel riser flag
(``rewards.riser_state``: horizontal-dominant wheel contact while stalled)
  - ``riser_lift`` +1: the flagged wheel (one per front / rear pair) swings.
  - ``riser_push`` -1: pressing on a riser face > 0.3 s without rising.
  - ``pair_double_lift`` -1: both wheels of a pair airborne while flagged (hop).
  - ``terrain_rise`` +3: ground climbed under the base while flagged (a hop
    changes clearance, not ground, so it pays nothing).
  - ``heading_hold`` (the base's, -0.5) also stops "turn away from the block
    and drive on".
  - While a wheel is flagged: ``wheel_air_dwell`` ramp 0.30 s and x0.2,
    ``joint_pos_penalty`` and ``front_leg_pose`` x0.4.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from mjlab.terrains import HfDiscreteObstaclesTerrainCfg

from xterra_loco.mjlab.terrains import BoxScatteredBlocksTerrainCfg

from .base_env_cfg_4389 import _HF_SCALE, _TILE_M
from .env_cfgs import AXLE_SITES
from .phase2_env_cfg_4389 import dhav1w_phase2_4389_env_cfg

_PROPORTIONS = {"flat": 0.3, "uneven": 0.25, "obstacles": 0.25, "blocks": 0.2}
_OBSTACLE_HEIGHT = (0.0, 0.15)  # m block height / pit depth, row 0 -> top row
_NUM_OBSTACLES = round(150 * (_TILE_M / 24.0) ** 2)  # 150 per 24 m tile
_OBSTACLE_PLATFORM_M = 3.0  # clear spawn platform
_OBSTACLES_FRAC = 0.6  # ceiling = target x this
_BLOCK_HEIGHT = (0.05, 0.12)  # m, row 0 -> top row; each block U[0.6, 1] x this
_BLOCK_COUNT = (40, 90)  # blocks inside the placement square, row 0 -> top row (~90 fit with a 1 m gap)
_BLOCK_SIZE = (0.4, 1.2)  # m block side, x and y drawn independently
_BLOCK_GAP = 1.0  # m flat ground between blocks (no impassable clusters)
_BLOCKS_MAX_RADIUS = 12.0  # m half-side of the placement square
_BLOCKS_MAX_TRIES = 5000
_BLOCKS_SPEED_CAP = 1.0  # m/s forward ceiling and max ||cmd_xy|| on blocks
_BLOCKS_PROMOTE_RATIO = 0.7


def _phase3_4389_rewards() -> dict[str, RewardTermCfg]:
    """Riser stepping. Weights from new_env_cfg (soumil's Stage 3)."""
    R = RewardTermCfg
    riser = {
        "sensor_name": "wheels_ground_contact",
        "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
    }
    return {
        "riser_lift": R(func=xr.riser_lift, weight=1.0, params=dict(riser)),
        "riser_push": R(func=xr.riser_push, weight=-1.0, params=dict(riser)),
        "pair_double_lift": R(func=xr.pair_double_lift, weight=-1.0, params=dict(riser)),
        "terrain_rise": R(
            func=xr.terrain_rise,
            weight=3.0,
            params={"height_sensor_name": "base_clearance", "h_ref": 0.10},
        ),
    }


def dhav1w_phase3_4389_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_4389_env_cfg(play=play)

    # ================= scene: terrain =================
    assert cfg.scene.terrain is not None
    gen = cfg.scene.terrain.terrain_generator
    assert gen is not None
    subs = dict(gen.sub_terrains)
    subs["obstacles"] = HfDiscreteObstaclesTerrainCfg(
        proportion=_PROPORTIONS["obstacles"],
        obstacle_height_mode="choice",  # blocks and pits, h and h/2
        obstacle_width_range=(0.3, 1.0),
        obstacle_height_range=_OBSTACLE_HEIGHT,
        num_obstacles=_NUM_OBSTACLES,
        platform_width=_OBSTACLE_PLATFORM_M,
        horizontal_scale=_HF_SCALE,
    )
    subs["blocks"] = BoxScatteredBlocksTerrainCfg(
        proportion=_PROPORTIONS["blocks"],
        height_range=_BLOCK_HEIGHT,
        count_range=_BLOCK_COUNT,
        size_range=_BLOCK_SIZE,
        min_gap=_BLOCK_GAP,
        max_radius=_BLOCKS_MAX_RADIUS,
        max_tries=_BLOCKS_MAX_TRIES,
    )
    for name, frac in _PROPORTIONS.items():
        subs[name].proportion = frac
    gen.sub_terrains = subs
    gen.num_cols = len(subs)

    # ================= rewards =================
    cfg.rewards.update(_phase3_4389_rewards())
    # Swinging a wheel over a riser is what this phase teaches: relax the
    # penalties that charge a swing while a wheel is flagged.
    cfg.rewards["wheel_air_dwell"].params = {
        **cfg.rewards["wheel_air_dwell"].params,
        "riser_relax": 0.8,
        "riser_ramp": 0.30,
    }
    cfg.rewards["joint_pos_penalty"].params = {
        **cfg.rewards["joint_pos_penalty"].params,
        "riser_relax": 0.6,
    }
    cfg.rewards["front_leg_pose"].params = {
        **cfg.rewards["front_leg_pose"].params,
        "riser_relax": 0.6,
    }

    if play:
        return cfg

    # ================= commands: twist (training) =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.terrain_speed_caps = {**twist.terrain_speed_caps, "blocks": _BLOCKS_SPEED_CAP}

    # ================= curriculum =================
    params = cfg.curriculum["speed_terrain_levels"].params
    params["column_fracs"] = {
        **params["column_fracs"],
        "obstacles": _OBSTACLES_FRAC,
        # Ceiling = target x frac; fixed at _BLOCKS_SPEED_CAP whatever the target.
        "blocks": _BLOCKS_SPEED_CAP / float(params["target"]),
    }
    params["promote_ratio_by_column"] = {"blocks": _BLOCKS_PROMOTE_RATIO}

    return cfg
