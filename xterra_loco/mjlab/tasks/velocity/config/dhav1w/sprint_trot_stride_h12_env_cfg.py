"""SprintTrotStride: SprintTrotSpecNoSlopeH12 (12-frame history, resumed from
model_33196) with stride, body-height and thigh/calf torque-limit terms, the
unscaled heading penalty, redundant rewards removed, a new terrain mix, 10-25
kg payload, and friction and pushes that harden with the terrain row.

Why (measured on model_33196 = SweepWideBlend and model_36195 = SpecNoSlopeBlend):

- After 33196 the policy lost its leg push: the 100 m dash top speed fell
  5.51 -> 4.23 m/s and thigh torque use at 5.5 m/s fell p90 89 % -> 64 %,
  while the wheels stayed saturated. Scored under the NoSlope reward set at
  a 5.5 m/s command on flat ground, 33196's gait earns MORE than 36195's
  without payload (9.77 vs 8.30 /s) but less with a 15 / 20 kg whole-body
  payload (2.88 vs 5.22, 0.74 vs 4.35 /s): with the payload the fast gait
  drifts off heading and the heading terms take the gap, heading_hold the
  largest (-1.06 /s at 15 kg, -2.46 at 20). heading_hold had become
  ``speed_scaled`` (x (1 + 0.5 |vx|)) in SprintTrotSpec; here it is back to
  its SweepWide form. The other heading terms (yaw-rate kernel and barrier,
  1 s yaw / lateral bias, off-direction, push recovery, mirror loss) stay.
- ``stride_stroke_length`` / ``stride_frequency``: longer stance strokes and
  shorter stride periods above 3.2-4.2 m/s, event-paid, thresholds at 33196's
  own median gait (see the constants).
- ``base_height_moving``: base 0.48 m above the terrain while moving (default
  pose 0.440 m; 33196 rides 0.46-0.48 m at speed).
- ``leg_torque_soft_limit``: thigh and calf torque use above 90 % of the
  DcMotor torque-speed curve is charged (33196 saturates them, p90 1.00, from
  5.5 m/s), so the stride terms drive the legs towards ~90 %.
- Rewards removed on ``term_audit_probe.py`` evidence (``REMOVED_REWARDS``):
  duplicates (|r| >= 0.82 with a kept term) and terms that carry no signal.
- Terrain: flat 30 %, blocks 15 %, obstacles 15 %, drop 10 %, random rough
  15 %, uneven 15 % (smooth Perlin bumps, 2 -> 12 cm). Blocks, obstacles and
  drop: 10 -> 15 cm with the row.
- Events: payload 10-25 kg (whole-robot COM shift +-7 / +-7 / 0-14 cm as
  before, 25 % carry none); wheel friction 0.6-1.0 on row 0 -> 0.25-1.5 with
  25 % split wheels on the last row; pushes 200 N / 0.1 s on row 0 -> 200-300
  N / 0.1-0.2 s on the last row.

Commands (vx to 6.5, vy 0.6, wz 1.1), per-terrain caps, mirror loss and the
12-frame history are kept. Only env terms change, so a 6-frame checkpoint
resumes through the H12 widening and an H12 checkpoint resumes as is.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains import HfPerlinNoiseTerrainCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES
from .sprint_trot_spec_env_cfg import ROUGH_YAW_GAIN
from .sprint_trot_spec_no_slope_env_cfg import TERRAIN_CAPS as NO_SLOPE_TERRAIN_CAPS
from .sprint_trot_spec_no_slope_h12_env_cfg import dhav1w_sprint_trot_spec_no_slope_h12_env_cfg

# ---- terrain
TERRAIN_PROPORTIONS = {
    "flat": 0.30,
    "blocks": 0.15,
    "obstacles": 0.15,
    "drop": 0.10,
    "random_rough": 0.15,
    "uneven": 0.15,
}
UNEVEN_TERRAIN = HfPerlinNoiseTerrainCfg(
    proportion=TERRAIN_PROPORTIONS["uneven"],
    size=(10.0, 10.0),
    height_range=(0.02, 0.12),  # peak-to-peak over the tile, grows with the row [m]
    octaves=3,
    scale=8.0,  # base octave: 8 bumps across the 10 m tile (~1.25 m), then 0.6 / 0.3 m
    resolution=0.2,  # heightfield grid >= 0.2 m (contact budget)
    horizontal_scale=0.2,
)
# step heights: the row's height goes 10 -> 15 cm on blocks, obstacles and drop
# (was 3 -> 15, 2 -> 10 with half-height pits, 3 -> 15); blocks keep their
# U[0.6 h, h] spread around the row's h
STEP_HEIGHT_RANGE = (0.10, 0.15)  # [m] row 0 -> last row
# per-terrain (start, ceiling) speed caps [m/s]: the smooth bumps start like random_rough
TERRAIN_CAPS = {**NO_SLOPE_TERRAIN_CAPS, "uneven": NO_SLOPE_TERRAIN_CAPS["random_rough"]}

# ---- events
PAYLOAD_MASS = (10.0, 25.0)  # [kg] was 10-20; 25 % of envs still carry none
# friction: row 0 -> last row (was 0.25-1.5 with 25 % split wheels on every row)
FRICTION_EASY, FRICTION_HARD = (0.6, 1.0), (0.25, 1.5)
FRICTION_SPLIT_EASY, FRICTION_SPLIT_HARD = 0.0, 0.25
# pushes stay 200-300 N for 0.1-0.2 s; the upper ends now grow with the row
# (row 0: 200 N for 0.1 s)

# ---- stride terms (speed-gated from 3.2 to 4.2 m/s like stance_retraction)
# model_33196 in this task's sim (flat, no payload, debounced as the rewards
# count): stroke median 0.259 / 0.225 / 0.212 m and stride period median
# 0.34 / 0.32 / 0.30 s at a 4.5 / 5.5 / 6.5 m/s command (it reaches 5.63 m/s at
# 6.5: shorter strokes as the command rises). So only what goes beyond its
# own gait pays:
STROKE_MIN = 0.20  # [m] its median stroke at speed; only the excess pays
STROKE_MAX = 0.35  # [m] cap
STRIDE_REF_PERIOD = 0.32  # [s] its median period at speed; shorter strides pay
STRIDE_MIN_PERIOD = 0.21  # [s] full pay: 0.32 / 1.55, the trot-range frequency rise of Heglund & Taylor 1988
# weights: ~12-15 strides/s over 4 legs at speed, so +0.075 m of stroke on
# every stride is ~+1.9 /s at 2.0, and a period of 0.26 s ~+2 /s at 0.25,
# the size of stance_retraction (1.8 /s) and sprint_speed (2.5 /s) there
STROKE_WEIGHT = 2.0  # per metre of stroke above STROKE_MIN, per stride
FREQUENCY_WEIGHT = 0.25  # per stride, at full shortening
# ---- body height: 33196 rides 0.462-0.480 m at 4.5-6.5 m/s and 0.417 m at 1 m/s;
# std 0.05 keeps a gradient from there (exp(-(0.063/0.05)^2) = 0.2)
HEIGHT_TARGET = 0.48  # [m] above terrain while moving
HEIGHT_STD = 0.05  # [m]
HEIGHT_WEIGHT = 1.0
# ---- thigh/calf torque use: 33196 runs thigh and calf at p90 1.00 (saturated)
# at 5.5-6.5 m/s, -0.33 /s at weight -2; doubled so saturating costs more than
# the stride terms pay for it
TORQUE_SOFT_LIMIT = 0.9
TORQUE_LIMIT_WEIGHT = -4.0

# ---- redundant rewards, from term_audit_probe.py on model_33196 in this task
# (1024 envs x 550 steps, all terrains and rows, payload, pushes, cap 5.5;
# runs/term_audit_33196_c55.txt). "var" = share of the summed per-step variance,
# i.e. of the learning signal; r = per-env-step correlation.
REMOVED_REWARDS = (
    "track_lin_vel_y_lin",  # r +0.96 with track_lin_vel_y
    "track_lin_vel_y_barrier",  # r +0.93 with track_lin_vel_y_lin, +0.82 with track_lin_vel_y
    "track_ang_vel_z_lin",  # r +0.88 with track_ang_vel_z_barrier, var 0.001
    "track_lin_vel_x_lin",  # var 0.000 beside track_lin_vel_x / _fine / _barrier
    "riser_lift",  # stair-riser terms: non-zero on 0.00 of steps, no stairs since SprintTrotSpec
    "terrain_rise",
    "joint_torques",  # weight -2e-5, var 0.000; leg_torque_soft_limit and energy_eff cover torque
)
# track_lin_vel_y keeps the lateral signal of the three: their stds add to ~2x its own
TRACK_Y_WEIGHT = 2.0  # was 1.0


def _set_terrain(cfg: ManagerBasedRlEnvCfg) -> None:
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is None:
        return
    gen.sub_terrains["uneven"] = UNEVEN_TERRAIN
    subs = gen.sub_terrains
    subs["blocks"].height_range = STEP_HEIGHT_RANGE
    subs["drop"].min_drop, subs["drop"].drop_height = STEP_HEIGHT_RANGE
    subs["obstacles"].obstacle_height_range = STEP_HEIGHT_RANGE
    subs["obstacles"].obstacle_height_mode = "fixed"  # raised blocks of the row's height, no pits
    if set(gen.sub_terrains) != set(TERRAIN_PROPORTIONS):
        raise ValueError(f"sub_terrains {sorted(gen.sub_terrains)} != {sorted(TERRAIN_PROPORTIONS)}")
    for name, share in TERRAIN_PROPORTIONS.items():
        gen.sub_terrains[name].proportion = share


def dhav1w_sprint_trot_stride_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotSpecNoSlopeH12 + stride, height and torque-limit terms, unscaled heading_hold, new terrain mix."""
    cfg = dhav1w_sprint_trot_spec_no_slope_h12_env_cfg(play=play)
    _set_terrain(cfg)
    names = tuple(cfg.scene.terrain.terrain_generator.sub_terrains) if cfg.scene.terrain is not None else ()
    cfg.commands["twist"].terrain_speed_caps = {n: start for n, (start, _ceil) in TERRAIN_CAPS.items()}

    R = cfg.rewards
    yaw = R["track_ang_vel_z_barrier"]
    yaw.params = {**yaw.params, "_gains": {n: ROUGH_YAW_GAIN for n in names if n != "flat"}}
    # heading_hold back to its SweepWide (model_33196) form
    heading = R["heading_hold"]
    heading.func = xr.heading_hold
    heading.params = {"command_name": "twist"}

    for name in REMOVED_REWARDS:
        R.pop(name)
    R["track_lin_vel_y"].weight = TRACK_Y_WEIGHT

    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    stride = {"sensor_name": "wheels_ground_contact", "site_cfg": axles, "command_name": "twist"}
    R["stride_stroke_length"] = RewardTermCfg(
        func=xr.stride_stroke_length, weight=STROKE_WEIGHT,
        params={**stride, "min_stroke": STROKE_MIN, "max_stroke": STROKE_MAX},
    )
    R["stride_frequency"] = RewardTermCfg(
        func=xr.stride_frequency, weight=FREQUENCY_WEIGHT,
        params={**stride, "ref_period": STRIDE_REF_PERIOD, "min_period": STRIDE_MIN_PERIOD,
                "min_stroke": STROKE_MIN},
    )
    R["base_height_moving"] = RewardTermCfg(
        func=xr.base_height_moving, weight=HEIGHT_WEIGHT,
        params={"height_sensor_name": "base_clearance", "command_name": "twist",
                "target": HEIGHT_TARGET, "std": HEIGHT_STD},
    )
    R["leg_torque_soft_limit"] = RewardTermCfg(
        func=xr.leg_torque_soft_limit, weight=TORQUE_LIMIT_WEIGHT,
        params={"soft_limit": TORQUE_SOFT_LIMIT,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_thigh_joint", ".*_calf_joint"))},
    )

    if play:  # play configs drop the curricula and the training events
        return cfg
    caps = cfg.curriculum["terrain_speed_caps"]
    caps.params = {**caps.params, "caps": dict(TERRAIN_CAPS)}
    tw = cfg.curriculum["tracking_weights"]
    tw.params = {**tw.params, "terms": tuple(t for t in tw.params["terms"] if t not in REMOVED_REWARDS)}
    _set_events(cfg)
    return cfg


def _set_events(cfg: ManagerBasedRlEnvCfg) -> None:
    """Payload to 25 kg; friction and push strength grow with the terrain row."""
    E = cfg.events
    E["payload"].params = {**E["payload"].params, "mass_range": PAYLOAD_MASS}
    E["push_force"].params = {**E["push_force"].params, "level_scale": True}
    friction = {
        "easy_range": FRICTION_EASY, "hard_range": FRICTION_HARD,
        "easy_split_frac": FRICTION_SPLIT_EASY, "hard_split_frac": FRICTION_SPLIT_HARD,
    }
    for name in ("foot_friction", "friction_change"):
        E[name].func = xdr.wheel_friction_by_level
        E[name].params = {**friction, "asset_cfg": E[name].params["asset_cfg"]}
