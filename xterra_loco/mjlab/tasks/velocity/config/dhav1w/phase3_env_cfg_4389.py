"""dhav1w team 4389 ladder, Phase 3: lifting the legs over curbs and blocks.

Builds on :func:`.phase2_env_cfg_4389.dhav1w_phase2_4389_env_cfg` (DR and
pushes stay on). Actor, critic and label groups are untouched, so this phase
warm-starts from a Phase 2 checkpoint; the critic already sees ``height_scan``.
The stepping terms are soumil's Phase3 Stage 3 set (``new_env_cfg.py``), which
climbed 20 steps of 8 and 10 cm with and without 10 kg.

Why boxes, and no heightfield ``obstacles`` column: MuJoCo joins heightfield
samples with straight lines, so with 0.2 m cells every heightfield block edge
is a ramp one cell wide (37 deg for 15 cm). The wheel rolls or is pushed up it,
the riser flag (horizontal force > 1.5 x vertical) never fires, and the column
teaches pushing instead of stepping. The PS's ~10 cm obstacles and our eval
course (blocks, stairs, hurdles) are box geoms: vertical faces. Rough ground
at speed stays covered by the ``uneven`` column.

Terrain
  - A ``blocks`` column (``BoxScatteredBlocksTerrainCfg``), appended last so
    the other column ids keep their meaning: separate box blocks with vertical
    faces, 0.4-1.2 m sides, at least 1 m of flat ground between them. Height
    5 -> 12 cm by row, each block U[0.6, 1] x that (row 0: 3-5 cm, rollable;
    top row: 7-12 cm, must be stepped), 40 -> 90 blocks in the central
    24 x 24 m of the 100 m tile (a 10 s episode at 1 m/s reaches ~10 m), since
    every block is a box geom.
  - Proportions flat 0.3, uneven 0.3, blocks 0.4.
Commands (blocks column, training)
  - Forward ceiling 2.0 m/s (the column curriculum), ||cmd_xy|| <= 2.0 m/s.
    The run behind this (2026-11-10_02-28-32, 1.0 m/s) held block level ~13
    of 19 with 0 % falls. Rows only promote once the cap reaches 2.0, so
    after a warm start they wait for the speed gate.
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
  - ``lift_limb_on_face`` +0.5 (soumil's Stage 2 carrot): upward wheel
    velocity relative to the base on wheels with horizontal-dominant contact
    while stalled (projected speed < clip(0.7 ||cmd||, 0.1, 1.5)). Soumil's
    Stage 3 started from a policy that already lifted (model_5800); ours
    starts from Phase 2's pure roller, and ``riser_lift`` pays only once a
    wheel is airborne, so this gives the gradient toward the first lift. Its
    Stage 2 partners are left out on purpose: ``wheel_stumble`` fired on the
    same state at -0.5 and netted pushing to ~0 (``riser_push`` replaces it),
    and ``body_lift_when_stalled`` paid for the nose-up hop (``terrain_rise``
    replaces it).
  - ``heading_hold`` (the base's, -0.5) also stops "turn away from the block
    and drive on".
  - Leg pose, strong unless a wheel is flagged. Weights ``joint_pos_penalty``
    -0.5 -> -1.0, ``front_leg_pose`` -0.5 -> -1.5, ``rear_hip_pose`` -0.5;
    while flagged, each is relaxed to the same -0.1 (``riser_relax`` 0.9,
    0.933, 0.8), so a swing over a riser costs what it did at x0.2 of -0.5.
    The 2026-11-10 run (1300 it) held its front legs bent low and forward and
    moved its legs at low speed on flat ground: the blind policy reads a low
    command as "maybe blocks" (every blocks command is <= 2 m/s) and hedges
    with a stepping stance. Gated on the riser flag (contact forces), not on
    the command, so stepping on blocks keeps its price.
  - While a wheel is flagged: ``wheel_air_dwell`` ramp 0.30 s and x0.2.
  - Trunk steadiness: ``ang_vel_xy`` -0.05 -> -0.15, ``flat_orientation``
    -2.5 -> -4.0 (terrain-relative), everywhere. The 1.0 m/s run's trunk
    wobbled visibly on blocks and uneven ground; the base's Go2 weights barely
    register on a 23-34 kg robot. Not relaxed while stepping.
  - No ``stall_relax`` on ``wheel_air_dwell`` (soumil's Stage 2, tried in the
    2026-11-10 run): "stalled" (< 0.1 m/s on a > 0.1 m/s command, held 0.5 s)
    is true at every low-speed start on any terrain, so it made lifting
    cheap at low speed everywhere. The riser flag covers the blocks, and
    ``lift_limb_on_face`` the lift before the flag sets.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.terrains import BoxScatteredBlocksTerrainCfg

from .env_cfgs import AXLE_SITES
from .phase2_env_cfg_4389 import dhav1w_phase2_4389_env_cfg

_PROPORTIONS = {"flat": 0.3, "uneven": 0.3, "blocks": 0.4}
_BLOCK_HEIGHT = (0.05, 0.12)  # m, row 0 -> top row; each block U[0.6, 1] x this
_BLOCK_COUNT = (40, 90)  # blocks inside the placement square, row 0 -> top row (~90 fit with a 1 m gap)
_BLOCK_SIZE = (0.4, 1.2)  # m block side, x and y drawn independently
_BLOCK_GAP = 1.0  # m flat ground between blocks (no impassable clusters)
_BLOCKS_MAX_RADIUS = 12.0  # m half-side of the placement square
_BLOCKS_MAX_TRIES = 5000
_BLOCKS_SPEED_CAP = 2.0  # m/s forward ceiling and max ||cmd_xy|| on blocks
_BLOCKS_PROMOTE_RATIO = 0.7
# Leg-pose weights; while a wheel is flagged each is relaxed to the same
# _LEG_POSE_FLAGGED_WEIGHT (riser_relax = 1 - flagged / |weight|).
_LEG_POSE_WEIGHTS = {
    "joint_pos_penalty": -1.0,  # Phase 1: -0.5
    "front_leg_pose": -1.5,  # Phase 1: -0.5
    "rear_hip_pose": -0.5,  # Phase 1: -0.5
}
_LEG_POSE_FLAGGED_WEIGHT = 0.1  # = 0.5 x 0.2, the previous run's flagged cost
_ANG_VEL_XY_WEIGHT = -0.15  # base: -0.05
_FLAT_ORIENTATION_WEIGHT = -4.0  # base: -2.5
# lift_limb_on_face stall bar: projected speed < clip(frac * ||cmd||, min, max)
_LIFT_STALL_FRAC = 0.7
_LIFT_STALL_BAR = (0.1, 1.5)  # m/s


def _phase3_4389_rewards() -> dict[str, RewardTermCfg]:
    """Riser stepping. Weights from new_env_cfg (soumil's Stage 3), plus his
    Stage 2 ``lift_limb_on_face`` carrot."""
    R = RewardTermCfg
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    riser = {"sensor_name": "wheels_ground_contact", "asset_cfg": axles}
    return {
        "lift_limb_on_face": R(
            func=gpr.lift_limb_on_face_contact,
            weight=0.5,
            params={
                "sensor_name": "wheels_ground_contact",
                "asset_cfg": axles,
                "command_name": "twist",
                "projected_velocity_frac": _LIFT_STALL_FRAC,
                "projected_velocity_min": _LIFT_STALL_BAR[0],
                "projected_velocity_max": _LIFT_STALL_BAR[1],
            },
        ),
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
    # Leg pose: strong off the riser flag, the same small cost on it.
    for name, weight in _LEG_POSE_WEIGHTS.items():
        term = cfg.rewards[name]
        term.weight = weight
        term.params = {
            **term.params,
            "riser_relax": 1.0 - _LEG_POSE_FLAGGED_WEIGHT / abs(weight),
        }
    # Trunk steadiness (wobble on blocks and uneven ground).
    cfg.rewards["ang_vel_xy"].weight = _ANG_VEL_XY_WEIGHT
    cfg.rewards["flat_orientation"].weight = _FLAT_ORIENTATION_WEIGHT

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
        # Ceiling = target x frac; fixed at _BLOCKS_SPEED_CAP whatever the target.
        "blocks": _BLOCKS_SPEED_CAP / float(params["target"]),
    }
    params["promote_ratio_by_column"] = {"blocks": _BLOCKS_PROMOTE_RATIO}

    return cfg
