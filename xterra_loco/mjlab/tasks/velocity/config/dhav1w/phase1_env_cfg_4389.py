"""dhav1w team 4389 ladder, Phase 1: flat and uneven ground up to rolling speed.

Builds on :func:`.base_env_cfg_4389.dhav1w_base_4389_env_cfg` and changes only
commands, rewards and curriculum settings, so the base's network contract
(actor, critic, label groups) is untouched and the next phase can warm-start
from this one.

Terrain
  - The base's flat and uneven columns (0.5 / 0.5); obstacles come in Phase 3.
Commands
  - Forward: speed target 4.0 m/s, so the column ceilings are flat 4.0 and
    uneven 3.2 m/s (the base's fractions). soumil's rolling policies reached
    3.55-3.77 m/s with the legs helping; past ~3.9 m/s the wheel motor only
    brakes. The tracking gate stops the cap where the robot actually is.
    Reverse stays at 1 m/s.
  - Probe lane, 10 %: one axis commanded above the env's cap (up to
    min(1.2 x cap, cap + 0.5)), never scored, so the next +0.1 m/s is not new.
  - Lateral +-1 m/s, yaw +-2 rad/s, both coupled to the forward command:
    ``|vy|`` fades linearly to 20 % of its cap at 3.3 m/s (fixed-axis wheels
    can't roll sideways, so lateral motion is stepped), and
    ``|vx * wz| <= 3 m/s^2`` (2 rad/s up to 1.5 m/s, 0.9 rad/s at 3.3).
  - 15 % pure-turn / pure-sidestep lane, down to 10 % of the axis cap, which
    keeps the full +-1 / +-2 range at vx = 0.
Rewards (on top of the base's core set)
  - Progress along the commanded direction, paid at most 1.05 x |cmd_xy|;
    off-direction motion penalised.
  - Rolling: wheel air dwell (relaxed under lateral / yaw commands, which need
    stepping), touchdown rate, leg pose (all legs, plus the front thighs and
    calves and the rear hips on their own), and hip actions penalised while vy and wz are 0.
  - Lateral stepping: diagonal-trot guidance while |vy_cmd| > 0.15 m/s.
  - Hardware: soft landing, wheel overload, sideways wheel scrub, joint limits,
    torque rate, wheel overspeed (> 44 rad/s, where the motor only brakes).
Events
  - The base's resets only. Robustness (friction, encoder bias, payload,
    pushes) is a later phase.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .base_env_cfg_4389 import dhav1w_base_4389_env_cfg, with_speed_target
from .env_cfgs import AXLE_SITES, LEG_JOINT_NAMES, POS_ACTION_TERMS, WHEEL_JOINT_NAMES

_TARGET = 4.0  # m/s flat ceiling; other columns follow the base's fractions
_PROBE_ENVS = 0.10
_WHEEL_OVERSPEED_LIMIT = 44.0  # rad/s; WHEEL_NO_LOAD_SPEED is 45
_X_REVERSE = 1.0  # m/s, the base's reverse limit
_Y_MAX = 1.0  # m/s
_WZ_MAX = 2.0  # rad/s
_MAX_TURN_ACCEL = 3.0  # m/s^2, |vx * wz|
_LATERAL_FADE_SPEED = _TARGET  # m/s at which |vy| is down to the min fraction
_LATERAL_FADE_MIN_FRAC = 0.2
_AXIS_ONLY_ENVS = 0.15
_AXIS_ONLY_MIN_FRAC = 0.1
_LEGS = ("FL", "FR", "RL", "RR")
_FRONT_LEG_JOINTS = ("FL_thigh_joint", "FR_thigh_joint", "FL_calf_joint", "FR_calf_joint")
_REAR_HIP_JOINTS = ("RL_hip_joint", "RR_hip_joint")


def _phase1_4389_rewards() -> dict[str, RewardTermCfg]:
    """Phase 1 additions. Weights from phase1_env_cfg / new_env_cfg."""
    R = RewardTermCfg
    return {
        # ---- getting up to speed ----
        # max_progress_rate is set to the speed target by with_speed_target.
        "directional_progress": R(
            func=gpr.directional_progress,
            weight=1.0,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                "max_progress_rate": _TARGET,
                "cmd_cap_factor": 1.05,
            },
        ),
        "off_direction": R(
            func=gpr.off_direction_penalty,
            weight=-0.5,
            params={
                "command_name": "twist",
                "lateral_scale": 0.5,
                "dead_zone": 0.1,
                "max_rate": 1.5,
                "command_threshold": 0.1,
            },
        ),
        # ---- rolling ----
        # Relaxed by up to 90 % under lateral (vy_ref 0.4) and yaw commands,
        # which need the wheels to step.
        "wheel_air_dwell": R(
            func=xr.wheel_air_dwell,
            weight=-1.0,
            params={
                "sensor_name": "wheels_ground_contact",
                "grace": 0.01,
                "ramp": 0.04,
                "command_name": "twist",
                "relax_max": 0.9,
                "vy_ref": 0.4,
                "wz_ref": _WZ_MAX,
            },
        ),
        "wheel_contact_cycles": R(
            func=xr.wheel_touchdown_rate,
            weight=-0.005,
            params={"sensor_name": "wheels_ground_contact"},
        ),
        "joint_pos_penalty": R(
            func=xr.joint_pos_penalty,
            weight=-0.50,
            params={
                "command_name": "twist",
                "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
                "stand_still_scale": 3.0,
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
            },
        ),
        # Hips at their default target while vy and wz are 0 (straight driving,
        # standing); free under lateral / yaw commands, which step and turn
        # with them. Replaces phase1's always-on joint_deviation_hip.
        # Raw action 1 = 0.125 rad of hip target.
        # Front legs only: the shared 12-joint norm above let the front
        # thighs reach forward at speed (longer wheelbase, lower trunk) for
        # little extra cost. Own term so these four joints pay on their own.
        "front_leg_pose": R(
            func=xr.joint_pos_penalty,
            weight=-0.50,
            params={
                "command_name": "twist",
                "asset_cfg": SceneEntityCfg("robot", joint_names=_FRONT_LEG_JOINTS),
                "stand_still_scale": 1.0,
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
            },
        ),
        # Rear hips on their own, like the front legs above: the rear wheels
        # drew in toward the centre line (seen under Phase 2's yaw moment and
        # y COM shift) and the shared norm barely charged it;
        # hip_action_straight is off whenever vy or wz is commanded.
        "rear_hip_pose": R(
            func=xr.joint_pos_penalty,
            weight=-0.50,
            params={
                "command_name": "twist",
                "asset_cfg": SceneEntityCfg("robot", joint_names=_REAR_HIP_JOINTS),
                "stand_still_scale": 1.0,
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
            },
        ),
        "hip_action_straight": R(
            func=xr.hip_action_when_straight,
            weight=-0.25,
            params={
                "command_name": "twist",
                "action_term_names": POS_ACTION_TERMS,
                "command_threshold": 0.1,
            },
        ),
        # ---- lateral stepping ----
        "lateral_trot_sync": R(
            func=xr.lateral_trot_sync,
            weight=0.5,
            params={
                "sensor_name": "wheels_ground_contact",
                "command_name": "twist",
                "vy_threshold": 0.15,
            },
        ),
        # ---- hardware ----
        "soft_landing": R(
            func=gpr.soft_landing,
            weight=-2.0e-3,
            params={
                "sensor_name": "wheels_ground_contact",
                "command_name": "twist",
                "command_threshold": 0.12,
            },
        ),
        "ground_reaction_force_moving": R(
            func=xr.ground_reaction_force_when_moving,
            weight=-2e-5,
            params={
                "sensor_name": "wheels_ground_contact",
                "command_name": "twist",
                "command_threshold": 0.1,
                "reference_force": 100.0,
                "max_excess": 150.0,
            },
        ),
        "wheel_slip": R(
            func=xr.wheel_slip,
            weight=-0.05,
            params={
                "sensor_name": "wheels_ground_contact",
                "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
                "wheel_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=tuple(f"{leg}_wheel_joint" for leg in _LEGS),
                    preserve_order=True,
                ),
                "lateral_only": True,
            },
        ),
        "joint_pos_limits": R(
            func=gpr.joint_pos_limits,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
        ),
        "joint_torque_rate": R(func=gpr.joint_torque_rate_l2, weight=-5.0e-8, params={}),
        # Past 45 rad/s mjlab's motor curve forces a grounded wheel to brake,
        # and the target clip (45) can't undo it (soumil Stage 5).
        "wheel_overspeed": R(
            func=xr.wheel_overspeed,
            weight=-0.005,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
                "limit": _WHEEL_OVERSPEED_LIMIT,
            },
        ),
    }


def dhav1w_phase1_4389_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_base_4389_env_cfg(play=play)

    # ================= rewards =================
    cfg.rewards.update(_phase1_4389_rewards())
    # Linear term below the 0.4405 m stance: the pure square at -5 let the
    # trunk crouch ~12 cm at 3.5-4 m/s for ~0.08/s. Added after the run behind
    # model_2400 (2026-11-09_01-14-39), which trained without it. Phase 2/3
    # inherit it.
    # Raised 0.05 -> 0.5 after Phase 2 run 2026-11-09_05-00-24: under payload
    # the sag grew 2.1 -> 3.9 cm and 0.05 cost only -0.002/s there (tracking
    # ~0.77). 0.5 makes 4 cm cost -0.11/s; max_error bounds the square on dips.
    cfg.rewards["base_height"].params["under_height_gain"] = 0.5
    cfg.rewards["base_height"].params["max_error"] = 0.3

    # ================= commands: twist =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.ranges.lin_vel_y = (-_Y_MAX, _Y_MAX)
    twist.ranges.ang_vel_z = (-_WZ_MAX, _WZ_MAX)
    twist.max_turn_accel = _MAX_TURN_ACCEL
    twist.lateral_fade_speed = _LATERAL_FADE_SPEED
    twist.lateral_fade_min_frac = _LATERAL_FADE_MIN_FRAC

    # Speed target: curriculum ceiling, x / averaged-xy kernels, progress cap.
    with_speed_target(cfg, _TARGET)

    if play:
        # The trained envelope (the viser joystick sizes its sliders from it).
        twist.ranges.lin_vel_x = (-_X_REVERSE, _TARGET)
        return cfg

    twist.rel_probe_envs = _PROBE_ENVS
    twist.rel_axis_only_envs = _AXIS_ONLY_ENVS
    twist.axis_only_min_frac = _AXIS_ONLY_MIN_FRAC

    return cfg
