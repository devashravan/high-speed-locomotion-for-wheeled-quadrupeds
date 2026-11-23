"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlock: Lat15 on
xTerra's measured leg-motor curve, with the terms that held the speed back at
commands above what the robot reaches relaxed.

Why (2026-11-23):

* **Leg motors.** xTerra measured the leg actuator on a dyno (21 Nov, all 12
  units, P50) and evaluates with that curve: ``tau(w) = min(38.71, 53.34 -
  0.9759 w - 0.04997 w^2)`` up to 24.3 rad/s at the joint, knee (2:1) torque x2
  at half the speed (zero at 12.15 rad/s, the speed its joint-speed check
  uses). mjlab's linear DC model we trained with is 2-5x weaker above
  ~10 rad/s (knee at 7.9 rad/s: 13.6 N.m vs 50.9; peak power 190 vs 419 W),
  so the policy never learned the stride the real motor allows. Hip / thigh
  and knee become :class:`MeasuredDcMotorActuatorCfg` (every DcMotor field
  kept, so ``deploy.yaml`` is unchanged), with a per-episode scatter
  (:func:`measured_motor_scatter`: torque +-8 % per joint, speed axis -5/+3 %
  per env, braking limit between the mirrored curve and the full 40 / 80 N.m,
  since there is no braking-side data). Speed-exam envs get the P50 motor.
* **Speed cap.** ``speed_from_tracking`` promoted only below ~0.35 / 0.1 x cap
  m/s of error, so the cap sat ~0.5 m/s above the held speed (scratch line:
  held ~4.5, cap 4.7-5.2 from iteration 3600 on). The bars become absolute:
  raise while the at-cap error is < ``CAP_UP_ERR``, lower above
  ``CAP_DOWN_ERR``, never more than ``CAP_MAX_DROP`` below the best cap, so the
  cap follows the held speed with a ~0.7 m/s lead (the 7.5 m/s teammate run
  used top + 0.6).
* **Terms that charged a command above ability** (``reward_balance_probe.py``;
  36899 ran 4.86 -> 4.68 m/s at cmd 6.0 -> 6.5, 37898 4.44 -> 4.17 at 5.5 ->
  6.5):

  - ``accel_pitch`` gated on the speed lag only, so at an unreachable command
    it charged the cruise pitch for the whole command (-1.0 /s): now only the
    first ``ACCEL_PITCH_MAX_TIME_S`` after the command is drawn;
  - ``flight_penalty`` -0.9 /s at 4.5 m/s, relaxed over 4.5 -> 5.5: now over
    ``FLIGHT_RELAX_V0`` -> ``FLIGHT_RELAX_V1``, below the wheel limit
    (45 rad/s x 0.086 m = 3.87 m/s), where the legs have to carry the speed;
  - ``stance_width`` (StableFast's -0.8, 0.18 m: -1.3 to -1.5 /s on 36899)
    back to the pre-StableFast -0.4, 0.17 m.

* **Touchdown rim match** (new, :func:`touchdown_rim_match`): above 3.87 m/s
  a wheel landing with its rim moving forward over the ground brakes the robot.
  Charged one-sided, at first contact only, with the wheel's absolute spin, so
  stance-phase leg sweep stays free (a stance-long slip charge cost the
  teammate run ~0.5 m/s).

The hardware-safety terms (calf / wheel over no-load, calf overrun, joint
limits, leg torque soft limit) stay. ``calf_over_no_load`` and
``leg_torque_soft_limit`` now read the measured curve (12.15 rad/s, curve
torque). Actor observations, actions, network and deploy contract unchanged.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.actuator import MeasuredDcMotorActuatorCfg
from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as k
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_h12_env_cfg,
)

# measured-motor scatter
TORQUE_SCALE_RANGE = (0.92, 1.08)
SPEED_SCALE_RANGE = (0.95, 1.03)
BRAKE_MIX_RANGE = (0.0, 1.0)

# speed cap follows the held speed
CAP_UP_ERR = 0.7
CAP_DOWN_ERR = 1.0
CAP_MAX_DROP = 0.5

ACCEL_PITCH_MAX_TIME_S = 2.0
FLIGHT_RELAX_V0 = 3.5
FLIGHT_RELAX_V1 = 4.0
STANCE_WIDTH_WEIGHT = -0.4
STANCE_MIN_HALF_WIDTH = 0.17
RIM_MATCH_WEIGHT = -0.05

_LEG_GROUPS = {
    # target_names_expr -> (curve ratio, joint-side zero-torque speed)
    (".*_hip_joint", ".*_thigh_joint"): (1.0, k.MEASURED_LEG_ZERO_SPEED),
    (".*_calf_joint",): (k.MEASURED_KNEE_RATIO, k.MEASURED_LEG_ZERO_SPEED / k.MEASURED_KNEE_RATIO),
}


def _measured_leg_actuators(cfg: ManagerBasedRlEnvCfg) -> None:
    """Hip / thigh and knee on the measured curve; every DcMotor field (gains,
    limits, armature, delay) kept, wheels unchanged."""
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts, swapped = [], 0
    for a in art.actuators:
        key = tuple(a.target_names_expr)
        if key in _LEG_GROUPS:
            ratio, no_load = _LEG_GROUPS[key]
            fields = {f.name: getattr(a, f.name) for f in dataclasses.fields(a)}
            a = MeasuredDcMotorActuatorCfg(
                **fields,
                curve_plateau=k.MEASURED_LEG_PLATEAU, curve_c0=k.MEASURED_LEG_C0,
                curve_c1=k.MEASURED_LEG_C1, curve_c2=k.MEASURED_LEG_C2,
                curve_ratio=ratio, no_load_speed=no_load,
            )
            swapped += 1
        acts.append(a)
    assert swapped == len(_LEG_GROUPS), f"expected {len(_LEG_GROUPS)} leg groups, swapped {swapped}"
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, articulation=dataclasses.replace(art, actuators=tuple(acts))
    )


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_h12_env_cfg(play=play)
    R = cfg.rewards

    # --- measured leg motors ---
    _measured_leg_actuators(cfg)
    cfg.events["motor_scatter"] = EventTermCfg(
        func=xdr.measured_motor_scatter, mode="reset",
        params={"torque_range": TORQUE_SCALE_RANGE, "speed_range": SPEED_SCALE_RANGE,
                "brake_mix_range": BRAKE_MIX_RANGE},
    )

    # --- speed cap follows the held speed ---
    if cfg.curriculum is not None and "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params.update(
            max_abs_err_up=CAP_UP_ERR, max_abs_err_up_frac=None,
            max_abs_err_down=CAP_DOWN_ERR, max_abs_err_down_frac=None,
            max_drop_below_best=CAP_MAX_DROP,
        )

    # --- terms that charged a command above ability ---
    R["accel_pitch"].params["max_time_s"] = ACCEL_PITCH_MAX_TIME_S
    R["flight_penalty"].params["_v0"] = FLIGHT_RELAX_V0
    R["flight_penalty"].params["_v1"] = FLIGHT_RELAX_V1
    R["stance_width"].weight = STANCE_WIDTH_WEIGHT
    R["stance_width"].params["min_half_width"] = STANCE_MIN_HALF_WIDTH

    # --- touchdown rim match ---
    assert "touchdown_rim_match" not in R
    R["touchdown_rim_match"] = RewardTermCfg(
        func=xr.touchdown_rim_match, weight=RIM_MATCH_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "site_cfg": SceneEntityCfg(
                "robot", site_names=("FL_axle", "FR_axle", "RL_axle", "RR_axle"), preserve_order=True
            ),
            "wheel_body_cfg": SceneEntityCfg(
                "robot", body_names=("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel"), preserve_order=True
            ),
            "wheel_radius": k.DHAV1W_WHEEL_RADIUS,
        },
    )
    return cfg
