"""dhav1w wheel feed-forward VPIES ladder, Phase 2: step over blocks, roll
everywhere else.

Builds on :func:`.phase1_env_cfg_wff_vpies.dhav1w_phase1_wff_vpies_env_cfg`
(randomisation, pushes and the stiff stance stay on). Actor, critic and label
groups are untouched, so this phase warm-starts from a Phase 1 checkpoint; the
critic already sees ``height_scan``. Standalone: nothing is imported from the
4389 ladder. Recipe: 4389 Phase 3 (soumil's Stage 3 stepping set plus his
Stage 2 ``lift_limb_on_face`` carrot) and 4389 Phase 2's energy bonus, with
the changes below.

Terrain
  - A ``blocks`` column (``BoxScatteredBlocksTerrainCfg``), appended last so
    the other column ids keep their meaning: separate box blocks with
    vertical faces (a heightfield edge is a one-cell ramp the wheel rolls up,
    which teaches pushing), 0.4-1.2 m sides, at least 1 m of flat ground
    between them, 40 -> 90 blocks in the central 24 x 24 m of the tile.
  - Height 5 -> 15 cm by row (PS: ~10 cm obstacles; 4389: 12 cm), each block U[0.6, 1] x that: row
    0 is 3-5 cm, the top row 9-15 cm, ~0.5 cm per row. Kinematically far
    inside the leg's reach: at the stance, within the soft joint limits, a
    front wheel lifts ~50 cm without moving more than 10 cm forward.
  - Proportions flat 0.34, uneven 0.33, blocks 0.33.
Commands (blocks column, training)
  - Forward ceiling and max ||cmd_xy|| 1.2 m/s on blocks; flat and uneven
    keep Phase 1's 3.3 / 2.64 m/s. vy stays 0: sideways stepping is a later
    phase (it needs the pose relaxed under vy commands, which this phase's
    "strict unless stuck" rule forbids).
Curriculum
  - Blocks rows promote at 65 % of the commanded displacement (90 %
    elsewhere): each block costs a stall and a step. Rows promote only once
    the column's cap reaches 1.2 m/s; the warm start restarts every cap at
    0.5 m/s and every env at row 0.
Rewards (on top of Phase 1's), keyed on the per-wheel riser flag
(``rewards.riser_state``: wheel contact force > 15 N and > 1.5 x vertical for
3 steps while the robot is below 70 % of its command; held 0.5 s after the
last face contact, cleared once the wheel lands >= 3 cm higher). The flag is
what "a wheel is stuck" means here; the policy never sees it.
  - ``lift_limb_on_face`` +1.5: upward wheel speed on face contact while
    stalled (the gradient toward the first lift; Phase 1 is a pure roller).
  - ``riser_lift`` +3: the flagged wheel (one per front / rear pair) swings.
  - ``riser_push`` -1: pressing on a face > 0.3 s without rising.
  - ``pair_double_lift`` -1: both wheels of a pair airborne while flagged.
  - ``terrain_rise`` +10: ground climbed under the base while flagged (a hop
    changes clearance, not ground, so it pays nothing).
  - Leg pose relaxed only while the matching wheel is stuck, to the same
    effective -0.1 as 4389: ``front_leg_pose`` (-1.5) on a front-wheel flag,
    ``rear_leg_pose`` (-1.5) on a rear-wheel flag, ``joint_pos_penalty``
    (-1.0) on any flag. ``hip_pose`` and ``hip_action_straight`` stay strict:
    stepping over a block is a thigh / calf motion, so the legs still may not
    spread. Gated on contact forces, not on the command: 4389's Phase 3 run
    read a low command as "maybe blocks" and moved its legs on flat ground.
  - While a wheel is flagged: ``wheel_air_dwell`` ramp 0.30 s and x0.2,
    ``wheel_contact_cycles`` x0.2 (soumil's Stage 3).
  - Trunk steadiness: ``ang_vel_xy`` -0.05 -> -0.15, ``flat_orientation``
    -2.5 -> -4.0 (terrain-relative), everywhere (4389's trunk wobbled on
    blocks). ``base_height`` stays at Phase 1's -10: if climbing stalls,
    relaxing it on the flag is the first knob.
  - ``energy_eff`` +0.5: the tracking-gated CoT bonus
    ``K_track * exp(-CoT / 0.4)`` (CoT is scored). Slowing down lowers
    ``K_track`` and the whole bonus, so it does not trade speed for energy;
    while stalled at a block it is ~0, so it does not tax the step.
  - Left out: ``stall_relax`` on ``wheel_air_dwell`` (cheap lifting at every
    low-speed start), ``body_lift_when_stalled`` (paid the nose-up hop),
    ``wheel_stumble`` (cancelled ``lift_limb_on_face``; ``riser_push``
    replaces it).
Tuning history
  - First run (2026-11-11_15-24-31) used stepping weights 0.5 / 1 / 3, a
    2.0 m/s blocks ceiling, 70 % promotion and proportions 0.3 / 0.3 / 0.4:
    flat and uneven converged, but blocks stalled at row ~7.5 (<= 11 cm)
    from iteration ~1180 to 2000, the cap bouncing 1.6-1.9 under 2.0, with
    stepping paying ~0.001-0.003 vs ~0.8 for tracking. Retuned to a
    1.5 m/s ceiling, 55 % promotion, weights 1.5 / 3 / 10 and 0.2 / 0.3 / 0.5.
  - Second run (2026-11-11_19-24-48, warm start from the first's 1999):
    blocks reached row ~11.5 (top row 19) by iteration ~1060, then froze for
    500 iterations: rows promote only while the cap is at its ceiling, and
    blocks rel_err 0.16-0.21 held the cap at 1.2-1.46 under 1.5. Ceiling
    lowered to 1.2 m/s so the tall rows get trained.
  - Third run (2026-11-11_22-17-06, warm start from the second's 1500):
    blocks reached the top row and cycled there (stepping reward ~100x the
    first run), but the eval course did not climb blocks above 10 cm and
    topped out at ~3.0 m/s. Heights cut to 5-15 cm (PS: ~10 cm), promotion
    raised to 65 %, proportions back toward flat (0.34 / 0.33 / 0.33).
Feed-forward note
  - A stalled robot's feed-forward still commands the full wheel speed (~23
    rad/s at 2 m/s), so the wheel presses into the face at its torque limit:
    the flag sets quickly and row 0 can be rolled over, but after 0.3 s
    ``riser_push`` charges it and the head must cancel the feed-forward
    (about -5 raw action units per wheel) to stop pushing. A lifted wheel
    keeps spinning at the command speed, so it lands rolling.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.terrains import BoxScatteredBlocksTerrainCfg

from .env_cfgs import AXLE_SITES
from .phase1_env_cfg_wff_vpies import dhav1w_phase1_wff_vpies_env_cfg

# ---- terrain ----
_PROPORTIONS = {"flat": 0.34, "uneven": 0.33, "blocks": 0.33}
_BLOCK_HEIGHT = (0.05, 0.15)  # m, row 0 -> top row; each block U[0.6, 1] x this
_BLOCK_COUNT = (40, 90)  # blocks inside the placement square, row 0 -> top row (~90 fit with a 1 m gap)
_BLOCK_SIZE = (0.4, 1.2)  # m block side, x and y drawn independently
_BLOCK_GAP = 1.0  # m flat ground between blocks (no impassable clusters)
_BLOCKS_MAX_RADIUS = 12.0  # m half-side of the placement square
_BLOCKS_MAX_TRIES = 5000

# ---- commands and curriculum on blocks ----
_BLOCKS_SPEED_CAP = 1.2  # m/s forward ceiling and max ||cmd_xy|| on blocks
_BLOCKS_PROMOTE_RATIO = 0.65

# ---- leg pose: strict unless the matching wheel is stuck ----
# Contact-sensor wheel order: FL, FR, RL, RR. None = any wheel.
_POSE_RISER_WHEELS = {
    "joint_pos_penalty": None,
    "front_leg_pose": (0, 1),
    "rear_leg_pose": (2, 3),
}
_LEG_POSE_FLAGGED_WEIGHT = 0.1  # effective |weight| while stuck (4389's)
_WHEEL_RISER_RELAX = 0.8  # wheel_air_dwell and wheel_contact_cycles x0.2 while stuck
_WHEEL_AIR_RISER_RAMP = 0.30  # s: a swing this long is still free while stuck

# ---- stepping ----
_LIFT_STALL_FRAC = 0.7  # lift_limb_on_face stall bar: projected < clip(frac x ||cmd||, min, max)
_LIFT_STALL_BAR = (0.1, 1.5)  # m/s

# ---- trunk steadiness ----
_ANG_VEL_XY_WEIGHT = -0.15  # base: -0.05
_FLAT_ORIENTATION_WEIGHT = -4.0  # base: -2.5

# ---- energy ----
_ENERGY_WEIGHT = 0.5  # soumil Stage 2 / 4389 Phase 2
_ROBOT_MASS_KG = 22.9  # nominal, as in the PS's CoT


def _phase2_wff_vpies_rewards(std_max: float) -> dict[str, RewardTermCfg]:
    """Stepping set (4389 Phase 3) and the energy bonus (4389 Phase 2).
    ``std_max``: the forward tracking kernel's, for the energy bonus's gate."""
    R = RewardTermCfg
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    riser = {"sensor_name": "wheels_ground_contact", "asset_cfg": axles}
    return {
        # ---- stepping over a riser ----
        "lift_limb_on_face": R(
            func=gpr.lift_limb_on_face_contact,
            weight=1.5,
            params={
                "sensor_name": "wheels_ground_contact",
                "asset_cfg": axles,
                "command_name": "twist",
                "projected_velocity_frac": _LIFT_STALL_FRAC,
                "projected_velocity_min": _LIFT_STALL_BAR[0],
                "projected_velocity_max": _LIFT_STALL_BAR[1],
            },
        ),
        "riser_lift": R(func=xr.riser_lift, weight=3.0, params=dict(riser)),
        "riser_push": R(func=xr.riser_push, weight=-1.0, params=dict(riser)),
        "pair_double_lift": R(func=xr.pair_double_lift, weight=-1.0, params=dict(riser)),
        "terrain_rise": R(
            func=xr.terrain_rise,
            weight=10.0,
            params={"height_sensor_name": "base_clearance", "h_ref": 0.10},
        ),
        # ---- energy ----
        # The tracking gate's std follows the forward kernel's (k x target).
        "energy_eff": R(
            func=xr.cot_efficiency,
            weight=_ENERGY_WEIGHT,
            params={
                "command_name": "twist",
                "mass_kg": _ROBOT_MASS_KG,
                "min_speed": 0.5,
                "cot_scale": 0.4,
                "std_max": std_max,
            },
        ),
    }


def dhav1w_phase2_wff_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_wff_vpies_env_cfg(play=play)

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
    std_max = cfg.rewards["track_lin_vel_x"].params["std_max"]
    cfg.rewards.update(_phase2_wff_vpies_rewards(std_max))
    # Leg pose: strict unless the matching wheel is stuck, then the same small cost.
    for name, wheels in _POSE_RISER_WHEELS.items():
        term = cfg.rewards[name]
        term.params = {
            **term.params,
            "riser_relax": 1.0 - _LEG_POSE_FLAGGED_WEIGHT / abs(term.weight),
            "riser_wheels": wheels,
        }
    # A swing over a riser is what this phase teaches.
    cfg.rewards["wheel_air_dwell"].params = {
        **cfg.rewards["wheel_air_dwell"].params,
        "riser_relax": _WHEEL_RISER_RELAX,
        "riser_ramp": _WHEEL_AIR_RISER_RAMP,
    }
    cfg.rewards["wheel_contact_cycles"].params = {
        **cfg.rewards["wheel_contact_cycles"].params,
        "riser_relax": _WHEEL_RISER_RELAX,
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
