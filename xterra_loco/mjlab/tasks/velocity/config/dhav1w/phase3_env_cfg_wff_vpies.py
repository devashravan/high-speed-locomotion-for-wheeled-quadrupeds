"""dhav1w wheel feed-forward VPIES ladder, Phase 3: past the rolling limit with
a leg-assisted skating stroke (wheels keep rolling, legs add the rest).

Builds on :func:`.phase2_env_cfg_wff_vpies.dhav1w_phase2_wff_vpies_env_cfg`
(randomisation, pushes, blocks and riser stepping stay on). Actor, critic and
label groups are untouched, so this phase warm-starts from a Phase 2
checkpoint. Standalone: nothing is imported from the 4389 ladder. Recipe:
soumil's Stage 5 / 5b speed set (CHANGES.md), with a trot instead of his
bound, our three grounded-wheel terms, and his sprint lane (see Commands).

Why legs. A non-slipping wheel pushes the robot with only tau / R, and the
motor's ceiling 14 (1 - w / 45) N m meets the rolling losses at 38.4 rad/s
(~3.3 m/s; ~3.0-3.1 m/s measured over ground, where the Phase 2 run topped
out). Past 45 rad/s (3.87 m/s) a grounded wheel can only brake. Faster than
that, a stance leg sweeps its axle backward, so its wheel rolls slower than
the body, where the motor still has torque, and the leg makes up the rest;
then it lifts for the forward swing. The feed-forward (target ~44 rad/s at
these commands) suits the stroke: a stance wheel rolling slower than its
target gets nearly the motor's whole torque; a swinging wheel spins up to the
target and must be slowed by the head before touchdown.

Speed gate g = clip((|vx_cmd| - 3.0) / 1.0, 0, 1), on the COMMAND, so the
policy sees the regime it is paid for. Below 3.0 m/s commanded everything is
Phase 2; g only scales the terms below. 3.0 rather than soumil's 3.2: rolling
tops out at ~3.0-3.1 m/s, so with 3.2 the commands rolling cannot reach would
get neither the stroke terms nor the relaxed pose, and the cap would stall
there.

Commands
  - Flat ceiling 5.5 m/s, uneven 0.8 x that (4.4), blocks 2.0 m/s (and max
    ||cmd_xy|| 2.0 on blocks). 5.5 rather than 6: a 10 s episode at 6 m/s
    leaves the 100 m tile from its centre.
  - Sprint lane (soumil's 5b): 50 % of flat and 30 % of uneven envs
    (~20 % of the fleet; never blocks) are commanded straight ahead at
    3.5-5.5 m/s whatever the cap, and never certify. The first run without it
    stalled: the flat cap sat at 3.4-3.6 m/s from iteration 640 to 2000 (the
    curriculum cannot raise a cap rolling cannot track), so the gate stayed
    <= 0.5 on a few envs and the stroke terms peaked at ~0.025/step, then
    faded.
  - Wider probe lane, kept: 20 % of envs (from 10 %), up to
    min(1.35 x cap, cap + 1.0) (from 1.2 x / +0.5). Probes train but never
    certify.
  - vy stays 0; yaw +-2 rad/s with |vx * wz| <= 3 m/s^2 (<= 0.6 rad/s at 5).
Curriculum
  - Target 5.5. Uneven and blocks rows promote once their cap reaches its
    Phase 2 ceiling (2.64 / 1.2 m/s; ``row_promote_cap_by_column``) instead
    of the new 4.4 / 2.0 ceiling, which the rough rows may never be tracked
    at: rows would otherwise freeze at row 0 (the warm start resets them),
    as Phase 2's first run froze its blocks rows at a 2.0 m/s ceiling.
  - Fall gate (0.06 / 0.15) and blocks promotion (65 %) as Phase 2.
  - Every cap starts at its Phase 2 ceiling (3.3 / 2.64 / 1.2 m/s;
    ``start_cap_by_column``) instead of 0.5 m/s. A warm start resets the caps,
    and at one 0.1 m/s step per episode the fifth and sixth runs each took
    ~650 iterations to climb back to 3.3 m/s at 6-9 % error, with only the
    sprint lane on stroke commands until then.
Rewards: speed
  - ``sprint_speed`` +1.0 per m/s above 3.0 (capped at the command and at
    5.5) on commands >= 3.5 m/s (soumil). The cap at the command is new: the
    third run's model_1600 overshot a 4 m/s command at 4.58 m/s. The x kernel (std 0.4 x cmd) still pays a 3.5 m/s
    roll 0.57 on a 5 m/s command, so tracking alone barely pays the stroke.
  - ``command_overspeed`` -2.0 per m/s of vx more than 0.1 m/s past the
    command, x g: the sixth run's model_800 ran 4.86 m/s on a 4.5 m/s
    command, which the 1.8 m/s-wide x kernel charged ~4 %.
Rewards: stroke (all x g; weights doubled after the first run, still well
below tracking's ~0.8 each)
  - ``stance_retraction`` +0.5: body faster than its grounded axles (soumil).
    The third run's +1.0 tucked the front legs in and pitched the nose up
    at speed (model_800 eval: pitch -0.072 rad at 4 m/s vs -0.014 at 3):
    a grounded sweep back paid, a sweep forward cost axle overspeed, so the
    legs ratcheted backward. ``axle_under_hip`` now holds the stance.
    Fades out across +-0.2 m/s around the command
    (``stance_retraction_to_command``): the fifth run's model_1999 ran
    4.57 m/s on a 4 m/s command, since the plain term paid a hard stroke
    the same on every command with the gate fully on. Its top speed had
    been flat at ~4.77 m/s since model_1700.
  - ``axle_under_hip`` -2.0, not relaxed: per m that an axle's base-frame x,
    averaged over 0.4 s, leaves its default-pose value by more than 4 cm. A
    stroke symmetric about the hip averages out; a drifted stance pays. The
    fourth run banded the instant x at +-6 cm, narrower than a 4 m/s stroke
    (13-20 cm per stance): the sprint lane fell from 3.3 to 3.0 m/s by
    iteration 543 as the stroke was dropped.
  - ``swing_clearance`` +10.0, paid at each touchdown: the swing's peak
    lift above the terrain (``foot_terrain_patch``), clamped at 6 cm. The
    third run trotted with tiny, low steps.
  - ``wheel_air_time`` +5.0, paid at each touchdown: swing time past
    0.12 s (third run: 0.08), clamped at 0.30 s (0.25), summed over the landing wheels (~0.17/s at
    10 touchdowns/s of 0.12 s swings). The second run paid the current air
    time from the first millisecond, so micro-lifts collected it.
  - ``trot_gait`` +0.4: pays only in diagonal support (one pair down, the
    other up), ramped over the first 0.10 s of swing (third run: 0.06); FL-RR and FR-RL share
    air / contact times. All four down, all four up (a hop) or one wheel
    up pays 0. The second run's version (pairs in sync, all four down
    > 0.05 s pays 0) paid a whole-body bounce in full, and the iteration
    1100 checkpoint pushed with stance retraction but only wobbled its
    wheels. A trot, not soumil's bound: each stance pair
    has a wheel on each side and at each end, so the trunk barely pitches
    (70 deg fall limit, pushes, payload) and two wheels keep rolling, the
    alternating skating stroke. His bound term gave a skating hop, not a
    bound. The mirror actor reaches a bound more easily; this term is what
    pulls it to the trot.
  - ``wheel_braking_slip`` -0.005 per W: sum over grounded wheels of
    F_n * max(0, (v_axle - wR) * sign(v_axle)), the power lost to the
    ground dragging a wheel (56 N at 0.7 m/s ~ 40 W -> -0.2/s per wheel).
  - ``wheel_negative_power`` -0.005 per W: sum over grounded wheels of
    max(0, -tau * w), the motor braking (a wheel dragged to 49 rad/s:
    ~61 W -> -0.3/s; a wheel held as a foot, -11 rad/s x 14 N m: ~154 W ->
    -0.77/s). Airborne wheels are free, so slowing a swinging wheel for its
    touchdown costs nothing.
  - ``grounded_axle_overspeed`` -1.0 per m/s: sum over grounded wheels of
    max(0, |v_axle| - 3.07): a grounded axle that fast should be swept back
    or lifted. This, not a "lift your legs" penalty, is what charges rolling
    past the limit: a brief tap cannot dodge it.
  - ``directional_progress`` cap 3.3 -> 5.5 (with_speed_target).
  - ``wheel_overspeed`` (-0.005, > 44 rad/s) stays from Phase 1.
Rewards: relaxed at speed, x (1 - r g)
  - r 0.9: ``joint_pos_penalty``, ``front_leg_pose``, ``rear_leg_pose``
    (on top of Phase 2's stuck-wheel relaxation), ``lin_vel_z``.
  - r 0.8: ``ang_vel_xy``.
  - r 1.0 (off): ``wheel_air_dwell``, ``wheel_contact_cycles``, ``energy_eff``
    (a strong energy term collapses top speed; AER).
  - r 0.8: ``soft_landing`` (strict until the third run: at 0.002 per N of
    peak touchdown force it logged -0.43 against ~+0.15 for every stroke
    term together, so lifting cost more than it paid) and
    ``ground_reaction_force_moving`` (0.5 before; up to ~1.8/s on running
    touchdowns at full weight).
  - r -3.0 (x4 at speed): ``flat_orientation``. ``base_height`` is strict.
    Both were r 0.2 in the sixth run (0.5 in the third), whose model_800
    reached 5.03 m/s by leaning 0.14 rad nose-down and crouching 5 cm from
    4 m/s up: the squared tilt cost ~0.06/s there.
  - r 0.5: ``action_rate``,
    ``smoothness``, ``wheel_action_rate``, ``wheel_action_smoothness``
    (wheel targets change every stride).
  - Strict: ``hip_pose``, ``hip_action_straight`` (the stroke is sagittal:
    the legs still may not spread), ``joint_pos_limits``, ``leg_contact``,
    ``self_collision``, ``heading_hold``, ``off_direction``, lateral
    ``wheel_slip`` and every Phase 2 stepping term.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .base_env_cfg_wff_vpies import with_speed_target
from .env_cfgs import AXLE_SITES, LEG_ORDER
from .phase2_env_cfg_wff_vpies import dhav1w_phase2_wff_vpies_env_cfg

# ---- speed ----
_TARGET = 5.5  # m/s flat ceiling (Phase 2: 3.3)
_X_REVERSE = 1.0  # m/s, the base's reverse limit
_GATE = (3.0, 4.0)  # m/s commanded: speed gate 0 -> 1
_COLUMN_FRACS = {"uneven": 0.8}  # x target; blocks is set in m/s below
_BLOCKS_SPEED_CAP = 2.0  # m/s forward ceiling and max ||cmd_xy|| on blocks (Phase 2: 1.2)

# ---- sprint lane: straight-ahead commands past the cap ----
_SPRINT_TERRAINS = {"flat": 0.5, "uneven": 0.3}  # column -> share of its envs
_SPRINT_RANGE = (3.5, _TARGET)  # m/s
_SPRINT_SPEED_WEIGHT = 1.0  # per m/s above the floor
_SPRINT_CMD_MIN = 3.5  # m/s commanded
_SPRINT_V_FLOOR = 3.0  # m/s achieved

# ---- probe lane: commands past the cap ----
_PROBE_ENVS = 0.20  # Phase 1: 0.10
_PROBE_GAIN = 1.35  # Phase 1: 1.2
_PROBE_ABS = 1.0  # m/s; Phase 1: 0.5

# ---- stroke rewards (all x speed gate) ----
_STANCE_RETRACTION_WEIGHT = 0.5  # third run: 1.0 (tucked the front legs)
_STANCE_RETRACTION_MARGIN = 0.2  # m/s around the command over which it fades out
_COMMAND_OVERSPEED_WEIGHT = -2.0  # per m/s of vx past the command + allowance
_COMMAND_OVERSPEED_ALLOWANCE = 0.1  # m/s, free (stride ripple)
_WHEEL_AIR_TIME_WEIGHT = 5.0  # per s of swing past the floor, per touchdown
_WHEEL_AIR_TIME_MIN = 0.12  # s, shorter lifts pay nothing; third run: 0.08
_WHEEL_AIR_TIME_MAX = 0.30  # s; third run: 0.25
_TROT_GAIT_WEIGHT = 0.4  # first run: 0.25
_TROT_MIN_AIR = 0.10  # s of swing for full trot pay; third run: 0.06
_SWING_CLEARANCE_WEIGHT = 10.0  # per m of peak swing lift, per touchdown
_SWING_CLEARANCE_MAX = 0.06  # m, higher steps earn nothing extra
# Wheels under the hips: axle x in the base frame at the default pose
# (FK of INIT_STATE), and the free band around it.
_AXLE_NOMINAL_X = (0.2291, 0.2291, -0.3077, -0.3077)  # m, FL FR RL RR
_AXLE_UNDER_HIP_BAND = 0.04  # m, on the averaged x; fourth run: 0.06 on the instant x
_AXLE_UNDER_HIP_TAU = 0.4  # s, averaging time constant (2-3 strides)
_AXLE_UNDER_HIP_WEIGHT = -2.0  # per m of drift past the band, not relaxed
_BRAKING_SLIP_WEIGHT = -0.005  # per W
_NEGATIVE_POWER_WEIGHT = -0.005  # per W
_AXLE_OVERSPEED_WEIGHT = -1.0  # per m/s; first run: -0.5
_AXLE_SPEED_LIMIT = 3.07  # m/s, grounded axle
_CONTACT_FORCE = 10.0  # N, a wheel counts as grounded

# ---- relaxed at speed: term -> r, scaled by (1 - r g) ----
# Terms with a native ``speed_relax`` parameter.
_NATIVE_RELAX = {
    "joint_pos_penalty": 0.9,
    "front_leg_pose": 0.9,
    "rear_leg_pose": 0.9,
    "wheel_air_dwell": 1.0,
    "wheel_contact_cycles": 1.0,
}
# Terms wrapped in ``rewards.speed_relaxed``.
_WRAPPED_RELAX = {
    "lin_vel_z": 0.9,
    "ang_vel_xy": 0.8,
    # Negative r tightens: x4 at speed (-4 -> -16). Sixth run (r 0.2): model_800
    # leaned 0.14 rad nose-down at 4.5-5.5 m/s for ~0.06/s. Third run: 0.5.
    "flat_orientation": -3.0,
    "action_rate": 0.5,
    "smoothness": 0.5,
    "wheel_action_rate": 0.5,
    "wheel_action_smoothness": 0.5,
    "ground_reaction_force_moving": 0.8,  # second run: 0.5
    "soft_landing": 0.8,  # second run: strict
    "energy_eff": 1.0,
}


def _speed_relaxed(term: RewardTermCfg, relax: float) -> None:
    """Wrap ``term`` in :func:`rewards.speed_relaxed` in place: its value is
    scaled by ``1 - relax * g``; its own params pass through untouched."""
    term.params = {
        "_inner": f"{term.func.__module__}.{term.func.__name__}",
        "_cmd": "twist",
        "_v0": _GATE[0],
        "_v1": _GATE[1],
        "_relax": relax,
        **term.params,
    }
    term.func = xr.speed_relaxed


def _phase3_wff_vpies_rewards() -> dict[str, RewardTermCfg]:
    """Speed past the rolling limit, and the stroke terms (each paid in
    proportion to the speed gate)."""
    R = RewardTermCfg
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    wheels = SceneEntityCfg(
        "robot", joint_names=tuple(f"{leg}_wheel_joint" for leg in LEG_ORDER), preserve_order=True
    )
    gate = {"command_name": "twist", "v0": _GATE[0], "v1": _GATE[1]}
    grounded = {
        "sensor_name": "wheels_ground_contact",
        "site_cfg": axles,
        "contact_force": _CONTACT_FORCE,
        **gate,
    }
    return {
        "sprint_speed": R(
            func=xr.sprint_speed,
            weight=_SPRINT_SPEED_WEIGHT,
            params={
                "command_name": "twist",
                "cmd_min": _SPRINT_CMD_MIN,
                "v_floor": _SPRINT_V_FLOOR,
                "v_ceiling": _TARGET,
            },
        ),
        "command_overspeed": R(
            func=xr.command_overspeed,
            weight=_COMMAND_OVERSPEED_WEIGHT,
            params={"allowance": _COMMAND_OVERSPEED_ALLOWANCE, **gate},
        ),
        "stance_retraction": R(
            func=xr.stance_retraction_to_command,
            weight=_STANCE_RETRACTION_WEIGHT,
            params={**grounded, "margin": _STANCE_RETRACTION_MARGIN},
        ),
        "wheel_air_time": R(
            func=xr.wheel_air_time,
            weight=_WHEEL_AIR_TIME_WEIGHT,
            params={
                "sensor_name": "wheels_ground_contact",
                "min_air": _WHEEL_AIR_TIME_MIN,
                "max_air": _WHEEL_AIR_TIME_MAX,
                **gate,
            },
        ),
        "trot_gait": R(
            func=xr.trot_gait,
            weight=_TROT_GAIT_WEIGHT,
            params={"sensor_name": "wheels_ground_contact", "min_air": _TROT_MIN_AIR, **gate},
        ),
        "swing_clearance": R(
            func=xr.swing_clearance,
            weight=_SWING_CLEARANCE_WEIGHT,
            params={
                "sensor_name": "wheels_ground_contact",
                "height_sensor_name": "foot_terrain_patch",
                "site_cfg": axles,
                "max_height": _SWING_CLEARANCE_MAX,
                **gate,
            },
        ),
        "axle_under_hip": R(
            func=xr.axle_under_hip,
            weight=_AXLE_UNDER_HIP_WEIGHT,
            params={
                "site_cfg": axles,
                "nominal_x": _AXLE_NOMINAL_X,
                "band": _AXLE_UNDER_HIP_BAND,
                "tau": _AXLE_UNDER_HIP_TAU,
            },
        ),
        "wheel_braking_slip": R(
            func=xr.wheel_braking_slip,
            weight=_BRAKING_SLIP_WEIGHT,
            params={**grounded, "wheel_cfg": wheels},
        ),
        "wheel_negative_power": R(
            func=xr.wheel_negative_power,
            weight=_NEGATIVE_POWER_WEIGHT,
            params={**grounded, "wheel_cfg": wheels},
        ),
        "grounded_axle_overspeed": R(
            func=xr.grounded_axle_overspeed,
            weight=_AXLE_OVERSPEED_WEIGHT,
            params={**grounded, "limit": _AXLE_SPEED_LIMIT},
        ),
    }


def dhav1w_phase3_wff_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_wff_vpies_env_cfg(play=play)

    # Phase 2's ceilings, before the new target replaces them: the rough
    # columns' rows keep promoting at the speeds they were trained at.
    prev = cfg.curriculum["speed_terrain_levels"].params if not play else None
    prev_ceilings = (
        {name: float(prev["target"]) * float(frac) for name, frac in prev["column_fracs"].items()}
        if prev is not None
        else {}
    )

    # ================= speed target =================
    # Curriculum ceiling, x / averaged-xy kernel widths, progress cap.
    with_speed_target(cfg, _TARGET)
    energy = cfg.rewards["energy_eff"]
    energy.params = {**energy.params, "std_max": cfg.rewards["track_lin_vel_x"].params["std_max"]}

    # ================= rewards =================
    cfg.rewards.update(_phase3_wff_vpies_rewards())
    for name, relax in _NATIVE_RELAX.items():
        term = cfg.rewards[name]
        term.params = {
            **term.params,
            "command_name": "twist",  # wheel_contact_cycles has none before this
            "speed_relax": relax,
            "speed_v0": _GATE[0],
            "speed_v1": _GATE[1],
        }
    for name, relax in _WRAPPED_RELAX.items():
        _speed_relaxed(cfg.rewards[name], relax)

    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    if play:
        # The trained envelope (the viser joystick sizes its sliders from it).
        twist.ranges.lin_vel_x = (-_X_REVERSE, _TARGET)
        return cfg

    # ================= commands: twist (training) =================
    twist.terrain_speed_caps = {**twist.terrain_speed_caps, "blocks": _BLOCKS_SPEED_CAP}
    twist.rel_probe_envs = _PROBE_ENVS
    twist.probe_gain = _PROBE_GAIN
    twist.probe_abs = _PROBE_ABS
    twist.sprint_terrains = dict(_SPRINT_TERRAINS)
    twist.sprint_range = _SPRINT_RANGE

    # ================= curriculum =================
    params = cfg.curriculum["speed_terrain_levels"].params
    params["column_fracs"] = {
        **params["column_fracs"],
        **_COLUMN_FRACS,
        "blocks": _BLOCKS_SPEED_CAP / _TARGET,
    }
    params["row_promote_cap_by_column"] = {
        name: prev_ceilings[name] for name in ("uneven", "blocks")
    }
    # The donor was certified at Phase 2's ceilings: start there, not at x_min.
    params["start_cap_by_column"] = dict(prev_ceilings)

    return cfg
