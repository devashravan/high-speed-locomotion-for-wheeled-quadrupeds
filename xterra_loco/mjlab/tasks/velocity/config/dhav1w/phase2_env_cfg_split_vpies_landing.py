"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "landing" (Exp A8): A7
(wheel room) unchanged, plus penalties on how the FRONT legs land and swing,
each with a guard against the ways around it. Train with
:func:`.split_vpies_landing_rl_cfg.dhav1w_split_vpies_landing_ppo_runner_cfg`
(A7 actor, wheel target soft limit 40 / 42 rad/s), warm-started from A7 run
2026-11-24_18-49-18_a7_wheelroom ``model_200.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_wheelroom.dhav1w_phase2_split_vpies_wheelroom_env_cfg`.
Every A7 term, termination, event, command, terrain and curriculum setting is
kept. Rewards only: the actor, its observations and deploy.yaml are A7's.

What A7 model_200 does at a 6.0 m/s command (MuJoCo, 2 kHz), against s77
(rith-run Robust3 final, 7.4 m/s at a 7.7 command):
  - front stances brake on net 97 % of the time (s77: pushes the landing
    braking back within the stance, net ~0);
  - the front knee straightens while the thigh brakes the forward swing,
    12 W per front leg (s77: 4 W), so the thigh stops a heavier, faster leg on
    its torque limit and lands the wheel sweeping slowly (+3.1 rad/s thigh
    10 ms before touchdown; s77 +5.2);
  - calves on their torque-speed limit 38 % of the time;
  - closest self pair: front knee and trunk, 8.3 cm (s77 at 7.7: 4.8 cm).

Changes against A7 (all penalties; nothing can be farmed)
  Levers
    1. ``front_stance_braking`` -0.5 per stance ratio: net braking impulse /
       vertical impulse of each front stance (contact-sensor substeps).
    2. ``front_swing_knee_overlap`` -0.005 per W: knee driving its
       extension while the thigh brakes the forward swing, front legs.
  Safety
    3. ``motor_operating_region`` -0.1: PD demand outside the motor
       torque-speed region, leg joints.
    4. ``wheel_clearance`` -30 per m: wheel centres closer than 2 r + 6 cm.
    5. ``front_thigh_back_stop`` -2: front thighs more than +25 deg back from
       default (front knee ~7 cm from the trunk), quadratic over 0.1 rad.
    6. ``front_touchdown_ahead`` -0.1 per unit: front axle landing more than
       10 cm ahead of the hip at the first loaded (> 10 N) contact, units of
       5 cm. Calibrated in the training env, where A7 model_200 lands +7.0 cm
       ahead (p90 9.3, max 10.8) at 6.0 m/s; the MuJoCo eval measures the same
       policy ~3.4 cm closer (+3.6, max 4.8), so 10 cm here is ~6.6 cm there.
  Guards for 2 (each 0 on A7 model_200 and on s77)
    7. ``front_touchdown_thigh_forward`` -0.1 per unit: thigh still swinging
       forward one step before touchdown, units of 2 rad/s.
    8. ``front_touchdown_knee_bend`` -0.1 per unit: knee > 8 deg more bent
       than default at touchdown, units of 0.1 rad.
    9. ``front_swing_floor`` -1: rim below 1.5 cm above the terrain while
       the thigh swings forward.
   10. ``front_knee_fold_cap`` -2: front knee folded more than 35 deg past
       default at speed, quadratic over 0.1 rad.
  11. Curriculum start caps at model_200's: flat 6.1, uneven 5.2, blocks 2.0,
      hurdles 2.5 m/s (same 6.5 m/s ceiling as A7).

The levers and guards 6-10 act on forward commands from 3.0 m/s, full from
4.0 (the split hands vx above 2.75 m/s to the legs), so standing, turning,
backward running and the obstacle columns (capped at 2.0 / 2.5 m/s) are
untouched. 3-5 are always on.

Watch (eval_policy + mechanics against A7 model_200 at 4.5 / 6.0 m/s), stop by
model_300 if any fails: front stance Fx toward 0 from -8 N; front late-swing
overlap < 8 W per leg; front touchdown knee within +-5 deg of +1.6; thigh
10 ms before touchdown > 0; front thigh range >= 29 deg (A7 34); knee-trunk
clearance >= 7 cm; no-wheel-down share <= 58 % (A7 55); pitch peak <= A7 + 2
deg; wheel peak <= 40 rad/s; body speed at 6.0 not below 5.9; falls not up.
TensorBoard: ``Episode_Reward/swing_negative_work`` should not fall by more
than ~30 % in 100 iterations (a thigh that stopped braking altogether).
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES, LEG_ORDER
from .phase2_env_cfg_split_vpies_wheelroom import dhav1w_phase2_split_vpies_wheelroom_env_cfg

_FRONT = ("FL", "FR")
_FRONT_WHEEL_IDS = (0, 1)  # contact-sensor columns, LEG_ORDER
_GATE = {"command_name": "twist", "v0": 3.0, "v1": 4.0}
_CONTACT = "wheels_ground_contact"

# ---- levers ----
_BRAKE_WEIGHT = -0.5  # per stance, x braking / vertical impulse
_OVERLAP_WEIGHT = -0.005  # per W

# ---- safety ----
_MOR_WEIGHT = -0.1
_WHEEL_CLEARANCE_WEIGHT = -30.0  # per m inside 2 r + margin
_WHEEL_CLEARANCE_MARGIN = 0.06  # m
_THIGH_BACK_WEIGHT = -2.0
_THIGH_BACK_LIMIT = math.radians(25.0)  # from default, + = thigh swung back
_AHEAD_WEIGHT = -0.1  # per touchdown, x excess units
_AHEAD_X_MAX = 0.10  # m, training-env measure (MuJoCo eval reads ~3.4 cm less)
_AHEAD_X_SCALE = 0.05  # m

# ---- guards for the knee-timing term ----
_TD_THIGH_WEIGHT = -0.1  # per touchdown, x units of 2 rad/s
_TD_KNEE_WEIGHT = -0.1  # per touchdown, x units of 0.1 rad
_TD_KNEE_MAX_BEND = math.radians(8.0)
_FLOOR_WEIGHT = -1.0
_FLOOR_HEIGHT = 0.015  # m
_FOLD_WEIGHT = -2.0
_FOLD_LIMIT = -math.radians(35.0)  # from default, - = knee folded
_OFFSET_SCALE = 0.1  # rad

# ---- curriculum starting point ----
_START_CAPS = {"flat": 6.1, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}  # m/s

LANDING_REWARD_NAMES = (
    "front_stance_braking",
    "front_swing_knee_overlap",
    "motor_operating_region",
    "wheel_clearance",
    "front_thigh_back_stop",
    "front_touchdown_ahead",
    "front_touchdown_thigh_forward",
    "front_touchdown_knee_bend",
    "front_swing_floor",
    "front_knee_fold_cap",
)


def dhav1w_phase2_split_vpies_landing_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_wheelroom_env_cfg(play=play)
    R = RewardTermCfg

    def joints(*names: str) -> SceneEntityCfg:
        return SceneEntityCfg("robot", joint_names=names, preserve_order=True)

    front_thighs = joints(*(f"{leg}_thigh_joint" for leg in _FRONT))
    front_calves = joints(*(f"{leg}_calf_joint" for leg in _FRONT))
    front_thigh_calf = joints(*(j for leg in _FRONT for j in (f"{leg}_thigh_joint", f"{leg}_calf_joint")))
    leg_joints = joints(*(f"{leg}_{j}_joint" for leg in LEG_ORDER for j in ("hip", "thigh", "calf")))
    front_hips = SceneEntityCfg("robot", body_names=tuple(f"{leg}_thigh_link" for leg in _FRONT), preserve_order=True)
    front_axles = SceneEntityCfg("robot", site_names=tuple(f"{leg}_axle" for leg in _FRONT), preserve_order=True)
    all_axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    wheels = SceneEntityCfg("robot", body_names=tuple(f"{leg}_wheel" for leg in LEG_ORDER), preserve_order=True)

    # ================= levers =================
    cfg.rewards["front_stance_braking"] = R(
        func=xr.front_stance_braking,
        weight=_BRAKE_WEIGHT,
        params={"sensor_name": _CONTACT, "wheel_ids": _FRONT_WHEEL_IDS, **_GATE},
    )
    cfg.rewards["front_swing_knee_overlap"] = R(
        func=xr.front_swing_knee_overlap,
        weight=_OVERLAP_WEIGHT,
        params={"sensor_name": _CONTACT, "asset_cfg": front_thigh_calf, "wheel_ids": _FRONT_WHEEL_IDS, **_GATE},
    )

    # ================= safety =================
    cfg.rewards["motor_operating_region"] = R(
        func=xr.motor_operating_region, weight=_MOR_WEIGHT, params={"asset_cfg": leg_joints},
    )
    cfg.rewards["wheel_clearance"] = R(
        func=xr.wheel_clearance,
        weight=_WHEEL_CLEARANCE_WEIGHT,
        params={"asset_cfg": wheels, "margin": _WHEEL_CLEARANCE_MARGIN},
    )
    cfg.rewards["front_thigh_back_stop"] = R(
        func=xr.joint_default_offset_excess,
        weight=_THIGH_BACK_WEIGHT,
        params={"asset_cfg": front_thighs, "upper": _THIGH_BACK_LIMIT, "scale": _OFFSET_SCALE},
    )
    cfg.rewards["front_touchdown_ahead"] = R(
        func=xr.front_touchdown_ahead,
        weight=_AHEAD_WEIGHT,
        params={
            "sensor_name": _CONTACT,
            "asset_cfg": front_hips,
            "site_cfg": front_axles,
            "wheel_ids": _FRONT_WHEEL_IDS,
            "x_max": _AHEAD_X_MAX,
            "x_scale": _AHEAD_X_SCALE,
            **_GATE,
        },
    )

    # ================= guards for the knee-timing term =================
    cfg.rewards["front_touchdown_thigh_forward"] = R(
        func=xr.front_touchdown_thigh_forward,
        weight=_TD_THIGH_WEIGHT,
        params={"sensor_name": _CONTACT, "asset_cfg": front_thighs, "wheel_ids": _FRONT_WHEEL_IDS, **_GATE},
    )
    cfg.rewards["front_touchdown_knee_bend"] = R(
        func=xr.front_touchdown_knee_bend,
        weight=_TD_KNEE_WEIGHT,
        params={
            "sensor_name": _CONTACT,
            "asset_cfg": front_calves,
            "wheel_ids": _FRONT_WHEEL_IDS,
            "max_bend": _TD_KNEE_MAX_BEND,
            **_GATE,
        },
    )
    cfg.rewards["front_swing_floor"] = R(
        func=xr.front_swing_floor,
        weight=_FLOOR_WEIGHT,
        params={
            "sensor_name": _CONTACT,
            "height_sensor_name": "foot_terrain_patch",
            "site_cfg": all_axles,
            "asset_cfg": front_thighs,
            "wheel_ids": _FRONT_WHEEL_IDS,
            "min_height": _FLOOR_HEIGHT,
            **_GATE,
        },
    )
    cfg.rewards["front_knee_fold_cap"] = R(
        func=xr.joint_default_offset_excess,
        weight=_FOLD_WEIGHT,
        params={"asset_cfg": front_calves, "lower": _FOLD_LIMIT, "scale": _OFFSET_SCALE, **_GATE},
    )

    # ================= start where model_200 is =================
    if not play:
        speed = cfg.curriculum["speed_terrain_levels"].params
        speed["start_cap_by_column"] = dict(_START_CAPS)

    return cfg
