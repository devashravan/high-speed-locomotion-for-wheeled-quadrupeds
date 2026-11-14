"""SprintTrotSweepWide trained on the problem statement's envelope: its
terrains (no stairs), forward commands to 6.5 m/s with lateral +-0.6 and yaw
+-1.1, a 10-20 kg payload that moves the whole robot's COM to the PS limits,
mostly lateral 0.1-0.2 s pushes, and wheel friction that changes during a run.

Why (SprintTrotSweepWideBlend, model_33196: custom eval 79.0, sim2sim speed and
stability sweeps, fall probe, mixed-course run):

- Speed: tops out at 5.5-5.6 m/s and slows down when asked for more (5.04 m/s
  at a 6 m/s command, 4.80 at 6.5): the sprint lane stopped at 6.0 m/s, so
  6.5 was never commanded. Sprint range, speed-cap ceiling, the progress and
  sprint rewards and the tracking std now reach 6.5.
- Heading: drifts right, growing with speed (-0.041 rad/s at 6 m/s; 8 / 21 /
  33 / 41 m sideways over the dash at 4 / 5 / 6 / 6.5 m/s). ``heading_hold``
  charged ~0.18 /s for it, the same price per radian at every speed, while the
  sideways drift per radian grows with speed: it is now scaled by
  ``1 + |cmd_x| / 2``. The mirror loss is raised in the paired rl cfg
  (:mod:`.moe_blend_sym_rl_cfg`).
- Commands: lateral +-0.5 -> +-0.6 and yaw +-1.0 -> +-1.1 (PS limits). Yaw
  stays at +-1.1 up to 4.5 m/s (``max_lat_acc`` 4.0 -> 4.95 m/s^2), above that
  ``|wz| <= 4.95 / |vx|``. Low-speed lateral tracking was 58 % off
  (custom eval ``lateral`` 0.41): ``track_lin_vel_y`` std 0.5 -> 0.3.
- Pushes: a 0.2 s push left it 3.2 m sideways with a 1.35 rad heading error
  on the course. Pushes are 200-300 N for 0.1-0.2 s (was 150-300 N, 0.1 s),
  70 % of them within 30 deg of the body's left or right, and
  ``push_recovery_lateral`` (-0.5) charges ``(v_y - cmd_y)^2`` during a push
  and 1 s after.
- Payload: ``pseudo_inertia`` moved only the base's COM (about 2.5-4 cm of
  the whole robot at the PS's 7 cm), and only ~4.5 % of envs carried >= 10 kg.
  Now 25 % carry nothing and 75 % carry 10-20 kg placed so the whole robot's
  COM moves U(+-7 cm) in x and y and U(0, 14 cm) up
  (:class:`.domain_randomization.whole_body_payload`), on every terrain and
  row. The speed exam's mean-action envs carry nothing, so the fleet speed cap
  still measures the bare robot.
- Friction: drawn once per run per env (0.25-1.5, all wheels equal). Now
  re-drawn every episode and again every 4-8 s, with 25 % of the draws giving
  each wheel its own value (split friction), so slips and the speed loss after
  them happen inside an episode.
- Terrain: slopes caused 25 % of falls at 4.5-6.5 m/s commands, blocks were
  the worst course section, and stairs are not in the PS. Columns are flat,
  uneven (1 -> 10 cm, now scaled with the row), obstacles (2-10 cm), blocks
  (3 -> 15 cm), drop (3 -> 15 cm) and 25 deg slopes up and down.
- Hard-terrain speed: slopes had no speed cap (commands up to the fleet cap,
  5.7 m/s). Each non-flat column now has its own cap, starting at 3.0 m/s on
  slopes, blocks and drop (4.0 obstacles, 4.5 uneven) and raised 0.25 m/s at a
  time while the column tracks it with few falls, up to 5.0 (5.5 on uneven
  and obstacles); lowered when it does not
  (:func:`.curriculums.terrain_speed_caps_from_tracking`).

Only env terms change (no observation, action or network change), so a
SprintTrotSweepWideBlend checkpoint resumes onto it. The terrain grid goes
from 6 to 7 columns, so terrain levels restart at row 0 on resume (the speed
cap is kept; ``TerrainCurriculumMixin``).
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.terrains import BoxScatteredBlocksTerrainCfg, HfDropPlatformTerrainCfg

from .sprint_trot_steady_env_cfg import _drop_stairs
from .sprint_trot_sweep_wide_env_cfg import dhav1w_sprint_trot_sweep_wide_env_cfg

# ---- terrain (proportion = share of envs spawned on the column)
TERRAIN_PROPORTIONS = {
    "flat": 0.20,
    "random_rough": 0.15,
    "hf_pyramid_slope": 0.15,
    "hf_pyramid_slope_inv": 0.15,
    "obstacles": 0.10,
    "blocks": 0.15,
    "drop": 0.10,
}
ROUGH_NOISE_RANGE = (0.01, 0.10)  # [m] x row difficulty (row 0 flat)
BLOCK_HEIGHT_RANGE = (0.03, 0.15)  # [m] row 0 -> last row; each block U[0.6 h, h]
BLOCK_COUNT_RANGE = (8, 50)
DROP_HEIGHT_RANGE = (0.03, 0.15)  # [m] pedestal height row 0 -> last row
ROUGH_YAW_GAIN = 2.0  # yaw barrier gain off flat ground (as SprintTrotStable)

# ---- commands
X_MAX = 6.5  # [m/s]
Y_MAX = 0.6  # [m/s] PS lateral limit
YAW_MAX = 1.1  # [rad/s] PS yaw limit
YAW_FULL_UP_TO = 4.5  # [m/s] full yaw range up to this forward speed
MAX_LAT_ACC = YAW_MAX * YAW_FULL_UP_TO  # 4.95 m/s^2
SPRINT_RANGE = (3.5, X_MAX)
TRACK_K = 0.4  # track_lin_vel_x std = k |cmd_x|, clipped (new_env_cfg._TRACK_K)
TRACK_Y_STD = 0.3  # [m/s] was 0.5

# ---- per-terrain speed caps: name -> (start, ceiling) [m/s]
TERRAIN_CAPS = {
    "random_rough": (4.5, 5.5),
    "obstacles": (4.0, 5.5),
    "hf_pyramid_slope": (3.0, 5.0),
    "hf_pyramid_slope_inv": (3.0, 5.0),
    "blocks": (3.0, 5.0),
    "drop": (3.0, 5.0),
}
TCAP_FLOOR, TCAP_STEP = 2.0, 0.25
TCAP_PROMOTE_ERR, TCAP_DEMOTE_ERR = 0.2, 0.35  # relative, stochastic rollouts
TCAP_FALL_UP, TCAP_FALL_DOWN = 0.10, 0.25
TCAP_MIN_COUNT, TCAP_MIN_EPISODES, TCAP_COOLDOWN = 20000, 100, 480

# ---- events
PUSH_FORCE = (200.0, 300.0)  # [N]
PUSH_DURATION_S = (0.1, 0.2)
PUSH_LATERAL_FRAC, PUSH_LATERAL_HALF_ANGLE = 0.7, math.radians(30.0)
PUSH_RECOVERY_WEIGHT, PUSH_RECOVERY_WINDOW_S = -0.5, 1.0
FRICTION_RANGE = (0.25, 1.5)
FRICTION_PER_WHEEL_FRAC = 0.25
FRICTION_CHANGE_S = (4.0, 8.0)
WHEEL_GEOMS = ("FL_wheel_collision", "FR_wheel_collision", "RL_wheel_collision", "RR_wheel_collision")
PAYLOAD_MASS = (10.0, 20.0)  # [kg]
PAYLOAD_ZERO_FRAC = 0.25
PAYLOAD_COM_XY = (-0.07, 0.07)  # [m] whole-robot COM shift, base frame
PAYLOAD_COM_Z = (0.0, 0.14)
PAYLOAD_HALF_SIZE = (0.10, 0.08, 0.05)  # [m] = scripts/_scene_load.PAYLOAD_HALF_SIZE

# ---- rewards
HEADING_SPEED_GAIN = 0.5  # heading_hold x (1 + gain |cmd_x|)


def _spec_terrain(cfg: ManagerBasedRlEnvCfg) -> None:
    """PS terrains: drop stairs, add blocks and drop, uneven scaled with the row."""
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is None:
        return
    _drop_stairs(cfg)
    subs = gen.sub_terrains
    rough = subs["random_rough"]
    rough.noise_range = ROUGH_NOISE_RANGE
    rough.scale_with_difficulty = True
    subs["blocks"] = BoxScatteredBlocksTerrainCfg(
        proportion=TERRAIN_PROPORTIONS["blocks"],
        height_range=BLOCK_HEIGHT_RANGE,
        count_range=BLOCK_COUNT_RANGE,
    )
    subs["drop"] = HfDropPlatformTerrainCfg(
        proportion=TERRAIN_PROPORTIONS["drop"],
        min_drop=DROP_HEIGHT_RANGE[0],
        drop_height=DROP_HEIGHT_RANGE[1],
    )
    if set(subs) != set(TERRAIN_PROPORTIONS):
        raise ValueError(f"sub_terrains {sorted(subs)} != {sorted(TERRAIN_PROPORTIONS)}")
    for name, share in TERRAIN_PROPORTIONS.items():
        subs[name].proportion = share


def _spec_events(cfg: ManagerBasedRlEnvCfg) -> None:
    """Lateral-biased pushes, whole-body payload, friction mix (training only)."""
    E = cfg.events
    E["push_force"].params = {
        **E["push_force"].params,
        "force_magnitude": PUSH_FORCE,
        "duration_s": PUSH_DURATION_S,
        "lateral_frac": PUSH_LATERAL_FRAC,
        "lateral_half_angle": PUSH_LATERAL_HALF_ANGLE,
    }
    E.pop("base_inertia")
    E.pop("foot_friction")
    wheels = SceneEntityCfg("robot", geom_names=WHEEL_GEOMS)
    friction = {"ranges": FRICTION_RANGE, "per_geom_frac": FRICTION_PER_WHEEL_FRAC}
    E["foot_friction"] = EventTermCfg(
        func=xdr.wheel_friction_mix, mode="reset", params={**friction, "asset_cfg": wheels},
    )
    E["friction_change"] = EventTermCfg(
        func=xdr.wheel_friction_mix, mode="interval", interval_range_s=FRICTION_CHANGE_S,
        params={**friction, "asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS)},
    )
    E["payload"] = EventTermCfg(
        func=xdr.whole_body_payload, mode="reset",
        params={
            "mass_range": PAYLOAD_MASS,
            "com_shift_x": PAYLOAD_COM_XY,
            "com_shift_y": PAYLOAD_COM_XY,
            "com_shift_z": PAYLOAD_COM_Z,
            "zero_frac": PAYLOAD_ZERO_FRAC,
            "half_size": PAYLOAD_HALF_SIZE,
            "exempt_speed_exam": True,
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
        },
    )


def dhav1w_sprint_trot_spec_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotSweepWide on the PS envelope: PS terrains, vx 6.5 / vy 0.6 /
    wz 1.1, whole-body payload, lateral pushes, changing friction, per-terrain
    speed caps, speed-scaled heading hold."""
    cfg = dhav1w_sprint_trot_sweep_wide_env_cfg(play=play)
    _spec_terrain(cfg)

    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_y = (-Y_MAX, Y_MAX)
    twist.ranges.ang_vel_z = (-YAW_MAX, YAW_MAX)
    twist.max_lat_acc = MAX_LAT_ACC
    twist.sprint_range = SPRINT_RANGE
    twist.terrain_speed_caps = {name: start for name, (start, _ceil) in TERRAIN_CAPS.items()}
    twist.terrain_cap_metrics = True

    R = cfg.rewards
    R["track_lin_vel_x"].params = {**R["track_lin_vel_x"].params, "std_max": TRACK_K * X_MAX}
    R["track_lin_vel_y"].params = {**R["track_lin_vel_y"].params, "std_min": TRACK_Y_STD, "std_max": TRACK_Y_STD}
    R["directional_progress"].params = {**R["directional_progress"].params, "max_progress_rate": X_MAX}
    R["sprint_speed"].params = {**R["sprint_speed"].params, "v_ceiling": X_MAX}
    heading = R["heading_hold"]
    heading.params = {
        "_inner": f"{xr.heading_hold.__module__}.{xr.heading_hold.__name__}",
        "_cmd": "twist",
        "_gain": HEADING_SPEED_GAIN,
        **heading.params,
    }
    heading.func = xr.speed_scaled
    yaw = R["track_ang_vel_z_barrier"]
    names = tuple(cfg.scene.terrain.terrain_generator.sub_terrains) if cfg.scene.terrain is not None else ()
    yaw.params = {**yaw.params, "_gains": {n: ROUGH_YAW_GAIN for n in names if n != "flat"}}
    R["push_recovery_lateral"] = RewardTermCfg(
        func=xr.push_recovery_lateral, weight=PUSH_RECOVERY_WEIGHT,
        params={"command_name": "twist", "event_name": "push_force", "window_s": PUSH_RECOVERY_WINDOW_S},
    )

    if play:  # play configs drop the curricula and the training events
        twist.ranges.lin_vel_x = (twist.ranges.lin_vel_x[0], X_MAX)
        return cfg

    C = cfg.curriculum
    C["speed_levels"].params = {**C["speed_levels"].params, "x_max": X_MAX}
    C["tracking_weights"].params = {**C["tracking_weights"].params, "cap_full": X_MAX}
    C["terrain_speed_caps"] = CurriculumTermCfg(
        func=curriculums.terrain_speed_caps_from_tracking,
        params={
            "command_name": "twist",
            "caps": dict(TERRAIN_CAPS),
            "floor": TCAP_FLOOR,
            "step": TCAP_STEP,
            "promote_err": TCAP_PROMOTE_ERR,
            "demote_err": TCAP_DEMOTE_ERR,
            "max_fall_frac_up": TCAP_FALL_UP,
            "min_fall_frac_down": TCAP_FALL_DOWN,
            "min_count": TCAP_MIN_COUNT,
            "min_episodes": TCAP_MIN_EPISODES,
            "cooldown_steps": TCAP_COOLDOWN,
        },
    )
    _spec_events(cfg)
    return cfg
