"""dhav1w team 4389 ladder, Phase 3: lifting the legs (stairs and curbs).

Builds on :func:`.phase2_env_cfg_4389.dhav1w_phase2_4389_env_cfg` (DR and
pushes stay on). Actor, critic and label groups are untouched, so this phase
warm-starts from a Phase 2 checkpoint; the critic already sees ``height_scan``.
The stepping terms are soumil's Phase3 Stage 3 set (``new_env_cfg.py``), which
climbed 20 steps of 8 and 10 cm with and without 10 kg.

Terrain
  - A ``stairs`` column (``BoxStairHillsTerrainCfg``), appended last so the
    other column ids keep their meaning: risers 5 -> 12 cm by row (the PS asks
    for ~10 cm obstacles; below 5 cm the wheel rolls over and only learns to
    push), 1 -> 4 steps per staircase, treads 0.40 -> 0.20 m. Hills fill only
    the central 30 x 30 m of the 100 m tile (a 10 s episode at 1 m/s covers
    10 m), since every riser is a box geom.
  - Proportions flat 0.3, uneven 0.25, obstacles 0.25, stairs 0.2.
Commands (stairs column, training)
  - Forward ceiling 1.0 m/s (the column curriculum), ||cmd_xy|| <= 1.0 m/s and
    |wz| <= 0.3 rad/s.
Curriculum
  - Stairs rows promote at 50 % of the commanded displacement (90 % elsewhere).
Rewards (on top of Phase 1's), keyed on a per-wheel riser flag
(``rewards.riser_state``: horizontal-dominant wheel contact while stalled)
  - ``riser_lift`` +1: the flagged wheel (one per front / rear pair) swings.
  - ``riser_push`` -1: pressing on a riser face > 0.3 s without rising.
  - ``pair_double_lift`` -1: both wheels of a pair airborne while flagged (hop).
  - ``terrain_rise`` +3: ground climbed under the base while flagged (a hop
    changes clearance, not ground, so it pays nothing).
  - ``heading_hold`` -0.5: heading drift on straight commands (stops "turn
    away from the stair and drive on").
  - While a wheel is flagged: ``wheel_air_dwell`` ramp 0.30 s and x0.2,
    ``joint_pos_penalty`` x0.4.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.terrains import BoxStairHillsTerrainCfg

from .env_cfgs import AXLE_SITES
from .phase2_env_cfg_4389 import dhav1w_phase2_4389_env_cfg

_PROPORTIONS = {"flat": 0.3, "uneven": 0.25, "obstacles": 0.25, "stairs": 0.2}
_STEP_HEIGHT = (0.05, 0.12)  # m riser, row 0 -> top row
_STAIR_MAX_STEPS = 4  # risers per staircase at the top row (1 at row 0)
_TREAD = (0.20, 0.40)  # m, 0.40 at row 0 -> 0.20 at the top row
_STAIRS_MAX_RADIUS = 15.0  # m half-side of the hill area around the tile centre
_STAIRS_SPEED_CAP = 1.0  # m/s forward ceiling and max ||cmd_xy|| on stairs
_STAIRS_YAW_CAP = 0.3  # rad/s
_STAIRS_PROMOTE_RATIO = 0.5


def _phase3_4389_rewards() -> dict[str, RewardTermCfg]:
    """Stair stepping. Weights from new_env_cfg (soumil's Stage 3)."""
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
        "heading_hold": R(func=xr.heading_hold, weight=-0.5, params={"command_name": "twist"}),
    }


def dhav1w_phase3_4389_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_4389_env_cfg(play=play)

    # ================= scene: terrain =================
    assert cfg.scene.terrain is not None
    gen = cfg.scene.terrain.terrain_generator
    assert gen is not None
    subs = dict(gen.sub_terrains)
    subs["stairs"] = BoxStairHillsTerrainCfg(
        proportion=_PROPORTIONS["stairs"],
        step_height_range=_STEP_HEIGHT,
        max_steps=_STAIR_MAX_STEPS,
        tread_range=_TREAD,
        max_radius=_STAIRS_MAX_RADIUS,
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

    if play:
        return cfg

    # ================= commands: twist (training) =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.terrain_speed_caps = {**twist.terrain_speed_caps, "stairs": _STAIRS_SPEED_CAP}
    twist.terrain_yaw_caps = {**twist.terrain_yaw_caps, "stairs": _STAIRS_YAW_CAP}

    # ================= curriculum =================
    params = cfg.curriculum["speed_terrain_levels"].params
    params["column_fracs"] = {
        **params["column_fracs"],
        # Ceiling = target x frac; fixed at 1.0 m/s whatever the target.
        "stairs": _STAIRS_SPEED_CAP / float(params["target"]),
    }
    params["promote_ratio_by_column"] = {"stairs": _STAIRS_PROMOTE_RATIO}

    return cfg
