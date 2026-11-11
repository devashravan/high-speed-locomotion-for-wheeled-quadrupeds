"""dhav1w wheel feed-forward VPIES ladder, Phase 1: roll up to rolling speed,
under domain randomisation, from scratch.

Builds on :func:`.base_env_cfg_wff_vpies.dhav1w_base_wff_vpies_env_cfg` and
changes only commands, events, rewards and curriculum settings, so the base's
network contract (actor, critic, label groups) is untouched and the next phase
can warm-start from this one. Standalone: nothing is imported from the 4389
ladder. Recipe: 4389 Phase 1 + 4389 Phase 2's randomisation, with the changes
below.

Speed: target 3.3 m/s (flat ceiling 3.3, uneven 0.8 x 3.3 = 2.64)
  - Rolling tops out near there. Wheel motor torque 14 * (1 - w/45) N m meets
    damping 0.0339 w + friction 0.2 + rolling resistance 0.01 m x ~56 N at
    w = 38.4 rad/s, i.e. 3.30 m/s with no slip (37.7 rad/s, ~3.24 m/s with
    +10 kg). A MuJoCo check (legs held at the stance, evaluator contact)
    reached the same wheel speeds but 3.07 m/s over ground (wheels hop and
    slip), as the base's ~3.1 m/s note says. A higher target (4389's 4.0)
    leaves 0.4-0.5 m/s of commands rolling cannot reach and pays leg-assisted
    gaits, which are a later phase's job.
  - The feed-forward alone (40 rad/s clamp, wheel damping gain 0.5) settles
    at ~2.9 m/s; the head adds the last ~0.2 m/s.
Commands
  - Forward: the curriculum's cap up to the target; reverse 1 m/s.
  - Lateral: none (vy = 0). Wheels cannot roll sideways, so vy needs
    stepping, which the stiff leg-pose terms below would price out. Added
    with the stepping phase (the command is already in the actor input, so a
    warm start still works).
  - Yaw +-2 rad/s with |vx * wz| <= 3 m/s^2 (2 rad/s up to 1.5 m/s,
    0.9 rad/s at 3.3). The feed-forward turns by skid steer.
  - Axis-only lane 35 %: half pure turns (1-2 rad/s, 50-100 % of the yaw cap), half
    draw the y axis, whose cap is 0, i.e. zero commands.
  - Probe lane 10 %: one axis above the env's cap (up to
    min(1.2 x cap, cap + 0.5)), never certified; a y probe is 0.
Events (4389 Phase 2's ranges, from step 0; play keeps the nominal robot)
  - Wheel friction 0.25-1.5, payload -1.1..+11.05 kg (20 % unloaded) with
    trunk COM +-7 cm x/y, -3..+14 cm z (about half the PDF's whole-robot
    envelope; the full one taught a braced stance), pushes 150-250 N for
    0.1 s every 5-10 s, encoder bias +-0.015 rad, yaw moment +-1.5 N m (0 in
    30 % of envs). From the start, so the long encoder learns to read the
    robot from its history and the stance never has to re-adapt to a
    warm-start shock (4389's Phase 2 spread its legs there).
Rewards (on top of the base's core set)
  - 4389 Phase 1's progress, rolling and hardware terms; ``off_direction``
    at 4389 Phase 2's -1.0 (lateral_scale 1.0, dead zone 0.05 m/s), which
    stopped the weave under randomisation. No ``lateral_trot_sync`` (no vy).
  - Stance held hard, linear terms (cost = weight x norm, per second):
    ``joint_pos_penalty`` -1.0 (all 12, x3 standing), ``front_leg_pose``
    -1.5, ``rear_leg_pose`` -1.5 (new), ``hip_pose`` -1.5 (all four hips,
    replaces the rear-only term), ``hip_action_straight`` -0.5,
    ``joint_pos_limits`` -2.0. Hips 0.15 rad out plus front thighs 0.3 rad
    forward costs ~1.6/s, against ~1/s per tracking kernel.
  - ``base_height`` -10 with linear gains 1.0 under / 0.5 over the target
    (4 cm sag -0.42/s, 10 cm -1.1/s, 4 cm high -0.22/s), max_error 0.3.
  - No energy term yet.
Curriculum
  - The base's, with 4389 Phase 2's fall gate (raise at <= 6 %, lower at
    > 15 %): pushes and payload make a stochastic rollout fall more often
    than the policy it averages.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .base_env_cfg_wff_vpies import dhav1w_base_wff_vpies_env_cfg, with_speed_target
from .env_cfgs import (
    AXLE_SITES,
    LEG_JOINT_NAMES,
    LEG_ORDER,
    PAYLOAD_ALPHA_RANGE,
    PAYLOAD_ZERO_FRAC,
    POS_ACTION_TERMS,
    WHEEL_JOINT_NAMES,
)

# ---- commands ----
_TARGET = 3.3  # m/s flat ceiling (rolling limit, see the module docstring)
_X_REVERSE = 1.0  # m/s, the base's reverse limit
_WZ_MAX = 2.0  # rad/s
_MAX_TURN_ACCEL = 3.0  # m/s^2, |vx * wz|
_PROBE_ENVS = 0.10
_AXIS_ONLY_ENVS = 0.35  # half draw y (cap 0 -> zero command), so ~17 % pure spins
_AXIS_ONLY_MIN_FRAC = 0.5  # pure spins at 1-2 rad/s: model_2499 stalled above 1

# ---- stance ----
_HIP_JOINTS = tuple(f"{leg}_hip_joint" for leg in LEG_ORDER)
_FRONT_LEG_JOINTS = ("FL_thigh_joint", "FR_thigh_joint", "FL_calf_joint", "FR_calf_joint")
_REAR_LEG_JOINTS = ("RL_thigh_joint", "RR_thigh_joint", "RL_calf_joint", "RR_calf_joint")
_ALL_LEGS_POSE_WEIGHT = -1.0  # 4389: -0.5
_GROUP_POSE_WEIGHT = -1.5  # front legs, rear legs, hips; 4389: -0.5 (front, rear hips)
_HIP_ACTION_STRAIGHT_WEIGHT = -0.5  # 4389: -0.25
_JOINT_POS_LIMITS_WEIGHT = -2.0  # 4389: -1.0
_BASE_HEIGHT_WEIGHT = -10.0  # base: -5.0
_BASE_HEIGHT_UNDER_GAIN = 1.0  # 4389: 0.5
_BASE_HEIGHT_OVER_GAIN = 0.5  # 4389: 0
_BASE_HEIGHT_MAX_ERROR = 0.3

# ---- hardware ----
_WHEEL_OVERSPEED_LIMIT = 44.0  # rad/s; WHEEL_NO_LOAD_SPEED is 45

# ---- events (4389 Phase 2's ranges) ----
_WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)
_FRICTION = (0.25, 1.5)
# Payload. alpha is log-scale: trunk mass x e^{2 alpha} against the 8.079 kg
# trunk, i.e. -1.1 to +11.05 kg (robot 22.91 kg nominal).
# The pseudo-inertia t shift moves the TRUNK COM by t metres; the whole robot
# moves by t x m_trunk / m_robot, which is 0.35 unloaded and 0.56 at +11 kg:
#   x/y  0.07 m  ->  +-3.9 cm loaded, +-2.5 cm unloaded
#   z    0.14 m  ->  +7.9 cm loaded,  +4.9 cm unloaded
# About half the PDF envelope. The full one (0.124 / 0.249 m on the trunk)
# taught 4389's Phase 2 a braced stance: the blind policy cannot tell a high,
# forward COM from the nominal one, so it braced for the worst case
# everywhere. Widen toward the PDF in a later phase once the stance holds.
_PAYLOAD_T_XY = (-0.07, 0.07)
_PAYLOAD_T_Z = (-0.03, 0.14)
_PUSH_FORCE_N = (150.0, 250.0)
_PUSH_DURATION_S = (0.1, 0.1)
_PUSH_COOLDOWN_S = (5.0, 10.0)
_ENCODER_BIAS = (-0.015, 0.015)
_YAW_MOMENT_NM = (-1.5, 1.5)
_YAW_MOMENT_ZERO_FRAC = 0.3

# ---- side motion and fall gate under randomisation (4389 Phase 2) ----
_OFF_DIRECTION_WEIGHT = -1.0
_OFF_DIRECTION_LATERAL_SCALE = 1.0
_OFF_DIRECTION_DEAD_ZONE = 0.05  # m/s
_MAX_FALL_FRAC_UP = 0.06  # base: 0.03
_MIN_FALL_FRAC_DOWN = 0.15  # base: 0.10


def _pose_term(joint_names, weight: float, stand_still_scale: float) -> RewardTermCfg:
    """Linear leg-pose deviation ``||q - q_default||`` over ``joint_names``."""
    return RewardTermCfg(
        func=xr.joint_pos_penalty,
        weight=weight,
        params={
            "command_name": "twist",
            "asset_cfg": SceneEntityCfg("robot", joint_names=joint_names),
            "stand_still_scale": stand_still_scale,
            "velocity_threshold": 0.1,
            "command_threshold": 0.1,
        },
    )


def _phase1_wff_vpies_rewards() -> dict[str, RewardTermCfg]:
    """Phase 1 additions to the base's core set."""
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
        # 4389 Phase 2's setting: under randomisation (yaw moment, COM shift
        # in y, pushes) Phase 1's -0.5 charged a 0.3 m/s weave only 0.05/s.
        "off_direction": R(
            func=gpr.off_direction_penalty,
            weight=_OFF_DIRECTION_WEIGHT,
            params={
                "command_name": "twist",
                "lateral_scale": _OFF_DIRECTION_LATERAL_SCALE,
                "dead_zone": _OFF_DIRECTION_DEAD_ZONE,
                "max_rate": 1.5,
                "command_threshold": 0.1,
            },
        ),
        # ---- rolling ----
        # Relaxed by up to 90 % under yaw commands (and lateral ones, once a
        # later phase adds them), which may need the wheels to step.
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
        # ---- stance: held hard, no spreading ----
        # Linear norms, so the first centimetres already cost. The 12-joint
        # term pulls everything back (x3 standing); the group terms make each
        # group pay on its own, since a shared norm barely charges a few joints
        # (4389: front thighs reaching forward, rear wheels drawn in).
        "joint_pos_penalty": _pose_term(LEG_JOINT_NAMES, _ALL_LEGS_POSE_WEIGHT, 3.0),
        "front_leg_pose": _pose_term(_FRONT_LEG_JOINTS, _GROUP_POSE_WEIGHT, 1.0),
        "rear_leg_pose": _pose_term(_REAR_LEG_JOINTS, _GROUP_POSE_WEIGHT, 1.0),
        "hip_pose": _pose_term(_HIP_JOINTS, _GROUP_POSE_WEIGHT, 1.0),
        # Hips at their default target while vy and wz are 0 (straight driving,
        # standing). Raw action 1 = 0.125 rad of hip target.
        "hip_action_straight": R(
            func=xr.hip_action_when_straight,
            weight=_HIP_ACTION_STRAIGHT_WEIGHT,
            params={
                "command_name": "twist",
                "action_term_names": POS_ACTION_TERMS,
                "command_threshold": 0.1,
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
        # Sideways scrub. A skid-steer turn in place at 2 rad/s drags the
        # wheels sideways at ~0.46-0.62 m/s, ~-0.11/s here: watch it on the
        # turn-only envs.
        "wheel_slip": R(
            func=xr.wheel_slip,
            weight=-0.05,
            params={
                "sensor_name": "wheels_ground_contact",
                "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
                "wheel_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=tuple(f"{leg}_wheel_joint" for leg in LEG_ORDER),
                    preserve_order=True,
                ),
                "lateral_only": True,
            },
        ),
        "joint_pos_limits": R(
            func=gpr.joint_pos_limits,
            weight=_JOINT_POS_LIMITS_WEIGHT,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
        ),
        "joint_torque_rate": R(func=gpr.joint_torque_rate_l2, weight=-5.0e-8, params={}),
        # Past 45 rad/s mjlab's motor curve forces a grounded wheel to brake,
        # and the target clip (45) can't undo it. The feed-forward stops at 40.
        "wheel_overspeed": R(
            func=xr.wheel_overspeed,
            weight=-0.005,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
                "limit": _WHEEL_OVERSPEED_LIMIT,
            },
        ),
    }


def _phase1_wff_vpies_events() -> dict[str, EventTermCfg]:
    """Randomisation and pushes; the base removed every non-reset event."""
    base = SceneEntityCfg("robot", body_names=("base",))
    return {
        "foot_friction": EventTermCfg(
            func=dr.geom_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=_WHEEL_GEOMS),
                "operation": "abs",
                "ranges": _FRICTION,
                "shared_random": True,  # one surface: all four wheels alike
            },
        ),
        "encoder_bias": EventTermCfg(
            func=dr.encoder_bias,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": _ENCODER_BIAS},
        ),
        "base_inertia": EventTermCfg(
            func=xdr.pseudo_inertia_with_zero_frac,
            mode="reset",
            params={
                "asset_cfg": base,
                "alpha_range": PAYLOAD_ALPHA_RANGE,
                "t1_range": _PAYLOAD_T_XY,
                "t2_range": _PAYLOAD_T_XY,
                "t3_range": _PAYLOAD_T_Z,
                "zero_frac": PAYLOAD_ZERO_FRAC,
                # Reset mode: a fresh unloaded set each draw, so no env is
                # pinned to the nominal robot for the whole run.
                "fixed_zero": False,
            },
        ),
        # The PS push as a force, so payload changes its effect.
        "push_force": EventTermCfg(
            func=xdr.horizontal_push_impulse,
            mode="step",
            params={
                "asset_cfg": base,
                "force_magnitude": _PUSH_FORCE_N,
                "duration_s": _PUSH_DURATION_S,
                "cooldown_s": _PUSH_COOLDOWN_S,
            },
        ),
        # After push_force in the dict, so it runs after it each step: the push
        # zeroes the whole base wrench when it expires, this rewrites the torque.
        "yaw_moment": EventTermCfg(
            func=xdr.constant_yaw_moment,
            mode="step",
            params={
                "asset_cfg": base,
                "torque_range": _YAW_MOMENT_NM,
                "zero_frac": _YAW_MOMENT_ZERO_FRAC,
            },
        ),
    }


def dhav1w_phase1_wff_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_base_wff_vpies_env_cfg(play=play)

    # ================= rewards =================
    cfg.rewards.update(_phase1_wff_vpies_rewards())
    height = cfg.rewards["base_height"]
    height.weight = _BASE_HEIGHT_WEIGHT
    height.params = {
        **height.params,
        "under_height_gain": _BASE_HEIGHT_UNDER_GAIN,
        "over_height_gain": _BASE_HEIGHT_OVER_GAIN,
        "max_error": _BASE_HEIGHT_MAX_ERROR,
    }

    # ================= commands: twist =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (-_WZ_MAX, _WZ_MAX)
    twist.max_turn_accel = _MAX_TURN_ACCEL

    # Speed target: curriculum ceiling, x / averaged-xy kernels, progress cap.
    with_speed_target(cfg, _TARGET)

    if play:
        # The trained envelope (the viser joystick sizes its sliders from it),
        # on the nominal robot (no randomisation events).
        twist.ranges.lin_vel_x = (-_X_REVERSE, _TARGET)
        return cfg

    twist.rel_probe_envs = _PROBE_ENVS
    twist.rel_axis_only_envs = _AXIS_ONLY_ENVS
    twist.axis_only_min_frac = _AXIS_ONLY_MIN_FRAC

    # ================= events: randomisation and pushes =================
    cfg.events.update(_phase1_wff_vpies_events())

    # ================= curriculum: fall gate under randomisation =================
    params = cfg.curriculum["speed_terrain_levels"].params
    params["max_fall_frac_up"] = _MAX_FALL_FRAC_UP
    params["min_fall_frac_down"] = _MIN_FALL_FRAC_DOWN

    return cfg
