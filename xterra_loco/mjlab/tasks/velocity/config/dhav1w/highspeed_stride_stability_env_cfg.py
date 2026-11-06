"""dhav1w ``highspeed_stride_stability`` env: ``highspeed_stride2`` + V2-Mid's climbing.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStrideStability-Dhav1w-Phase3``, for
``--warm_start`` from a ``highspeed_stride2`` checkpoint (``model_3500``). Same
network, observations and actions; deploy contract unchanged. Builds on
:func:`.highspeed_stride2_env_cfg.dhav1w_highspeed_stride2_env_cfg`.

Why: ``highspeed_stride2`` model_3500 cruises ~5.2 m/s on flat ground but, on the
continuous course at a 6.0 / 6.5 m/s command, hits 52 deg roll on the blocks,
loses its heading after them and does not finish. It trains on only 15 % of
2-10 cm heightfield obstacles, mostly below the 8.6 cm wheel radius and
scattered so it can drive around them: stepping is never required. The V2-Mid
stage (``umang-old`` commit 247de41: V2 + V2-Hard + V2-Step + Mid) taught the
VPIES policy to cross blocks, and then stairs and the drop. V2's progress clip,
70 deg ``fell_over``, linear yaw term and stall-relaxed air dwell are already in
this chain (``new_env_cfg``); the reward functions below are the same code.

M1. Terrain: V2-Hard's ``curb_rings`` (every heading crosses every ring, no
    bypass) and ``blocks`` (separated, no impassable clusters) columns,
    2 -> 14 cm with difficulty (V2-Mid's range). Appended LAST so the existing
    column ids keep their meaning. Mix: flat 0.30, rough 0.10, slopes
    0.075 + 0.075, obstacles 0.10, stairs 0.10, curb_rings 0.15, blocks 0.10.
M2. ``||cmd_xy||`` capped at 3.0 m/s on ``curb_rings`` / ``blocks`` (the
    ``terrain_speed_caps`` the stairs column already uses), promotion bar 0.5
    of the commanded displacement there. The FLEET speed cap is untouched: the
    flat column, its exam and the dash lane keep running at full speed. Without
    the column cap a 6 m/s command into a 14 cm block can never meet the
    promotion bar, so those envs would sit at the lowest rows and never see a
    real obstacle. The stairs column's cap goes 1.0 -> 2.0 m/s (yaw cap 0.3
    and promotion bar 0.5 unchanged): on the course model_3500 already climbed
    the stairs at ~2.3 m/s, and a blind policy meets stairs at whatever speed it
    is commanded, so 1.0 trained a much slower climb than it is asked for. Not
    3.0: risers up to 12 cm on 0.20-0.40 m treads come every few tenths of a
    metre, unlike the >= 1 m gaps between rings and blocks.
M3. ``lift_limb_on_face`` +0.6 (V2-Mid): upward wheel motion while stalled
    (projected speed < 0.5 x |cmd|) AND pressing a vertical face.
M4. ``body_lift_when_stalled`` +0.25 (V2-Mid's strict gate: command > 0.3 m/s,
    projected speed < 0.15 m/s): trunk climbs onto the obstacle.
M5. ``joint_deviation_hip`` -0.10 -> -0.25 (V2-Mid): hips stop splaying onto
    obstacle edges; also aimed at stride2's -7.5 deg roll lean.
M6. Hop-vs-step metrics (``mdp/step_metrics.py``) under ``Episode_Metrics/``.
M7. Speed cap starts at 6.0 m/s (stride2 ended near 6.3), so the warm start does
    not re-earn its speed; stride2's exam, stride rewards and dash lane stay.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import step_metrics as sm
from xterra_loco.mjlab.terrains import BoxCurbRingsTerrainCfg, BoxScatteredBlocksTerrainCfg

from .env_cfgs import AXLE_SITES
from .highspeed_stride2_env_cfg import dhav1w_highspeed_stride2_env_cfg

_TERRAIN_PROPORTIONS = {          # M1 (sums to 1.0; new columns last)
    "flat": 0.30,
    "random_rough": 0.10,
    "hf_pyramid_slope": 0.075,
    "hf_pyramid_slope_inv": 0.075,
    "obstacles": 0.10,
    "stairs": 0.10,
    "curb_rings": 0.15,
    "blocks": 0.10,
}
_OBSTACLE_HEIGHT = (0.02, 0.14)   # M1 [m]
_OBSTACLE_SPEED_CAP = 3.0         # M2 [m/s], max ||cmd_xy|| on the new columns
_STAIRS_SPEED_CAP = 2.0           # M2 [m/s], max ||cmd_xy|| on stairs (new_env_cfg: 1.0)
_OBSTACLE_PROMOTE_RATIO = 0.5     # M2
_LIFT_WEIGHT = 0.6                # M3
_LIFT_STALL_FRAC = 0.5            # M3
_BODY_LIFT_WEIGHT = 0.25          # M4
_BODY_LIFT_PARAMS = {"command_threshold": 0.3, "body_velocity_threshold": 0.15,
                     "max_assist_rate": 0.5}
_HIP_DEVIATION_WEIGHT = -0.25     # M5
_X_START = 6.0                    # M7 [m/s]
_NEW_COLUMNS = ("curb_rings", "blocks")


def dhav1w_highspeed_stride_stability_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``highspeed_stride2`` + curb-ring / block terrain and V2-Mid's climbing terms."""
    cfg = dhav1w_highspeed_stride2_env_cfg(play=play)
    R = cfg.rewards

    # ================= M1: terrain =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        subs = dict(gen.sub_terrains)
        subs["curb_rings"] = BoxCurbRingsTerrainCfg(proportion=0.0, height_range=_OBSTACLE_HEIGHT)
        subs["blocks"] = BoxScatteredBlocksTerrainCfg(proportion=0.0, height_range=_OBSTACLE_HEIGHT)
        assert list(subs) == list(_TERRAIN_PROPORTIONS), list(subs)
        for name, p in _TERRAIN_PROPORTIONS.items():
            subs[name].proportion = p
        assert abs(sum(s.proportion for s in subs.values()) - 1.0) < 1e-9
        gen.sub_terrains = subs

    # ================= M3: wheel lift at a face while stalled =================
    R["lift_limb_on_face"] = RewardTermCfg(
        func=gpr.lift_limb_on_face_contact,
        weight=_LIFT_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
            "command_name": "twist",
            "projected_velocity_frac": _LIFT_STALL_FRAC,
        },
    )

    # ================= M4: trunk onto the obstacle while stalled =================
    R["body_lift_when_stalled"] = RewardTermCfg(
        func=gpr.body_lift_when_stalled,
        weight=_BODY_LIFT_WEIGHT,
        params={"command_name": "twist", **_BODY_LIFT_PARAMS},
    )

    # ================= M5: hips near default =================
    R["joint_deviation_hip"].weight = _HIP_DEVIATION_WEIGHT

    # ================= M6: hop-vs-step metrics (log only) =================
    height = {"sensor_name": "base_clearance"}
    cfg.metrics = dict(cfg.metrics)
    cfg.metrics.update(
        {
            "base_vz_abs": MetricsTermCfg(func=sm.base_vz_abs),
            "base_clearance_max": MetricsTermCfg(func=sm.base_clearance, params=height, reduce="max"),
            "base_high": MetricsTermCfg(func=sm.base_high, params=height),
            "airborne_wheels": MetricsTermCfg(func=sm.airborne_wheels),
            "flight": MetricsTermCfg(func=sm.flight),
            "long_air": MetricsTermCfg(func=sm.long_air),
        }
    )

    # ================= M2, M7: column caps and starting speed cap =================
    if not play:
        twist = cfg.commands["twist"]
        twist.terrain_speed_caps = {
            **twist.terrain_speed_caps, **{c: _OBSTACLE_SPEED_CAP for c in _NEW_COLUMNS},
            "stairs": _STAIRS_SPEED_CAP,
        }
        terr = cfg.curriculum["terrain_levels"]
        terr.params = {
            **terr.params,
            "promote_ratio_by_terrain": {
                **terr.params["promote_ratio_by_terrain"],
                **{c: _OBSTACLE_PROMOTE_RATIO for c in _NEW_COLUMNS},
            },
        }
        speed = cfg.curriculum["speed_levels"]
        speed.params = {**speed.params, "x_start": _X_START}

    return cfg
