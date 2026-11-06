"""dhav1w team 4389 ladder, Phase 1: every terrain up to rolling speed.

Builds on :func:`.base_env_cfg_4389.dhav1w_base_4389_env_cfg` and changes only
commands, rewards and curriculum settings, so the base's network contract
(actor, critic, label groups) is untouched and the next phase can warm-start
from this one.

Commands
  - Forward: speed target 3.3 m/s (pure rolling tops out ~3.1 m/s), so the
    column ceilings are flat 3.3, uneven 2.64, obstacles 1.98 m/s (the base's
    fractions). Reverse stays at 1 m/s.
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
    stepping), touchdown rate, leg pose, and hip actions penalised while vy
    and wz are 0.
  - Lateral stepping: diagonal-trot guidance while |vy_cmd| > 0.15 m/s.
  - Hardware: soft landing, wheel overload, sideways wheel scrub, joint limits,
    torque rate.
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
from .env_cfgs import AXLE_SITES, LEG_JOINT_NAMES, POS_ACTION_TERMS

_TARGET = 3.3  # m/s flat ceiling; other columns follow the base's fractions
_X_REVERSE = 1.0  # m/s, the base's reverse limit
_Y_MAX = 1.0  # m/s
_WZ_MAX = 2.0  # rad/s
_MAX_TURN_ACCEL = 3.0  # m/s^2, |vx * wz|
_LATERAL_FADE_SPEED = _TARGET  # m/s at which |vy| is down to the min fraction
_LATERAL_FADE_MIN_FRAC = 0.2
_AXIS_ONLY_ENVS = 0.15
_AXIS_ONLY_MIN_FRAC = 0.1
_LEGS = ("FL", "FR", "RL", "RR")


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
        # Light: stops long hops on flat ground; stepping where it's needed
        # (stalled at an obstacle, lateral / yaw commands) is nearly free.
        "wheel_air_dwell": R(
            func=xr.wheel_air_dwell,
            weight=-0.2,
            params={
                "sensor_name": "wheels_ground_contact",
                "grace": 0.01,
                "ramp": 0.04,
                "command_name": "twist",
                "relax_max": 0.9,
                "vy_ref": 0.4,
                "wz_ref": _WZ_MAX,
                "stall_relax": 0.8,
                "stall_relax_hold": 0.5,
            },
        ),
        # Nearly off while moving (legs free to step and absorb bumps); the
        # standing scale keeps the standing posture at -1.0 as before.
        "joint_pos_penalty": R(
            func=xr.joint_pos_penalty,
            weight=-0.05,
            params={
                "command_name": "twist",
                "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
                "stand_still_scale": 20.0,
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
            },
        ),
        # Hips at their default target while vy and wz are 0 (straight driving,
        # standing); free under lateral / yaw commands, which step and turn
        # with them. Replaces phase1's always-on joint_deviation_hip.
        # Raw action 1 = 0.125 rad of hip target.
        "hip_action_straight": R(
            func=xr.hip_action_when_straight,
            weight=-0.50,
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
    }


def dhav1w_phase1_4389_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_base_4389_env_cfg(play=play)

    # ================= rewards =================
    cfg.rewards.update(_phase1_4389_rewards())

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

    twist.rel_axis_only_envs = _AXIS_ONLY_ENVS
    twist.axis_only_min_frac = _AXIS_ONLY_MIN_FRAC

    return cfg
