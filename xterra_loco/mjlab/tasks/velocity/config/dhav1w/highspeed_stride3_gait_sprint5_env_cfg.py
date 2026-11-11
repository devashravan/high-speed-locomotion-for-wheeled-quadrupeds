"""dhav1w ``highspeed_stride3_gait_sprint5`` env: gait_sprint4's 6.5 m/s made
hardware-safe, with one clean gait from 4 to 7 m/s, a calibrated stance at rest
and turning at speed.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint5-Dhav1w-Phase3``
(``highspeed_stride3_gait_sprint5_rl_cfg.py``). Same actor / critic observations,
actions, network and deploy contract as gait_sprint4: gait_sprint4 ``model_300``
warm-starts as is. Builds on
:func:`.highspeed_stride3_gait_sprint4_env_cfg.dhav1w_highspeed_stride3_gait_sprint4_env_cfg`.
Plan and measurements: project docs ``claude/sprint5-plan.md`` and
``claude/eval-v3.md``. Train with ``--max_delay 6`` (S2).

Eval v3 on gait_sprint4 model_300 (``--vmax 7.0``, 103 rollouts): no falls; but
same-side front / rear wheels touch at >= 20 ms action latency (9 / 12
randomised field dashes); rear calves past the real stop 12-23 % of the time
from 5 m/s; stance at rest 0.19 rad off ``default_joint_pos``; yaw at 6.3 m/s
0.22 of the command; a trot with landing bounces (share 0.31-0.45) at 3.5-5.5
m/s turning into a one-wheel-at-a-time gallop from 5.5 m/s (diagonal contact
correlation ~0, roll std 2.0-2.25 deg); no bounce at 6-7 m/s.

S. HARDWARE SAFETY
S1. New ``wheel_clearance`` (-30 per metre inside the margin, always on): wheel
    centres closer than two radii + 6 cm cost (:func:`rewards.wheel_clearance`;
    ~0.9 / s at 3 cm inside, ~1.8 / s at contact, against ~2 / s of sprint pay).
S2. Action delay 0-30 ms instead of 5-20 ms: ``train.py --max_delay 6`` (a CLI
    override; the actuator constants are not edited).
S3. Training-only calf extension stop -0.86 -> -0.94 rad (judge clarification
    #2): the robot's spec in THIS task's scene gets the narrower range
    (:func:`get_spec_training_calf_margin`); ``deploy.yaml`` has no joint ranges
    and the proxy / sim2sim load the real MJCF (-0.86).
S4. ``calf_end_stop`` (-30) at a fixed weight (no dual ascent), margin 0.05 ->
    0.02 rad from the training stop (i.e. >= 0.10 rad short of the real one).
G. CLEAN GAIT 4-7 m/s
G1. ``trot_gait`` +1.0 -> +2.5 (flying trot; HOUND trots at 6.5 m/s).
G2. New ``touchdown_bounce`` (-0.2 per re-touch 10-40 ms after lift-off, > 3.5 m/s).
G3. New ``body_vz_run`` (-2.0 x vz^2) and ``body_rollpitch_run`` (-0.05 x
    |w_xy|^2) above 3.5 m/s (the existing ones fade to 10-20 % at speed).
G4. ``touchdown_cycle`` ``min_air`` 0.02 -> 0.04 s.
G5. ``leg_saturation`` -1.0 adaptive -> -0.3 fixed; new ``leg_torque_balance``
    (-2.0, std of the per-leg thigh / calf torque use, > 3.5 m/s).
G6. New ``stride_regularity`` (-0.1 per touchdown, |T - T_mean| / T_mean, > 4 m/s).
G7. Leg smoothness at speed lighter: ``leg_action_rate_run`` -0.06 -> -0.02,
    ``leg_smoothness_run`` -0.03 -> -0.01.
P. STANCE AT REST
P1. New ``stand_pose`` (-2.0): leg offsets from ``default_joint_pos`` and
    tilt at zero command.
P2. Stop lane (``XTerraSprint5VelocityCommand``): 15 % of dash episodes release
    the stick at U(3, 8) s; standing envs 15 -> 20 %.
Y. YAW AT SPEED
Y1. ``lat_acc_max`` 2.5 -> 3.5 m/s^2 (static tip-over 5.47).
Y2. Dashes: straight share 0.3 -> 0.15; new ``track_yaw_run`` (+1.0,
    yaw tracking against the safe target, > 4 m/s).
Y3. New ``turn_outward_lean`` (-1.0).
C. ROBUSTNESS
C2. Ground / motor randomisation: rolling 0.005-0.02 m, contact time constant
    0.02-0.035 s, motor x0.88-1.1.

Schedule: every new or changed penalty ramps in over iterations 0-300 (the
``phase_b`` curriculum, start 0, no dual ascent); ``calf_end_stop`` and
``wheel_clearance`` are always on.
"""

import dataclasses

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import get_spec
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    XTerraSprint3VelocityCommandCfg,
    XTerraSprint5VelocityCommandCfg,
)

from .highspeed_stride3_gait_sprint4_env_cfg import (
    _LEG_JOINTS,
    _STEPS_PER_IT,
    _dotted,
    dhav1w_highspeed_stride3_gait_sprint4_env_cfg,
)
from .new_env_cfg import _LEGS

# S
_CALF_UPPER_REAL = -0.86                # [rad] MJCF / real robot
_CALF_UPPER_TRAIN = -0.94               # [rad] training model only
_CALF_MARGIN = 0.02                    # [rad] from the training stop
_WHEEL_CLEARANCE_WEIGHT = -30.0
_WHEEL_CLEARANCE_MARGIN = 0.06          # [m] rim to rim
# G
_TROT_WEIGHT = 2.5
_BOUNCE_WEIGHT = -0.2
_BODY_VZ_RUN_WEIGHT = -2.0
_BODY_ROLLPITCH_RUN_WEIGHT = -0.05
_TOUCHDOWN_MIN_AIR = 0.04
_LEG_SAT_WEIGHT = -0.3
_LEG_BALANCE_WEIGHT = -2.0
_STRIDE_REG_WEIGHT = -0.1
_LEG_RATE_RUN_WEIGHT = -0.02
_LEG_SMOOTH_RUN_WEIGHT = -0.01
# P
_STAND_POSE_WEIGHT = -2.0
_REL_STOP_DASH = 0.15
_STOP_AFTER = (3.0, 8.0)
_REL_STANDING = 0.2
# Y
_LAT_ACC_MAX = 3.5
_DASH_STRAIGHT_FRAC = 0.15
_YAW_RUN_WEIGHT = 1.0
_TURN_LEAN_WEIGHT = -1.0
# C
_ROLLING = (0.005, 0.02)
_TIMECONST = (0.02, 0.035)
_MOTOR_SCALE = (0.88, 1.1)
# schedule
_RAMP = 300 * _STEPS_PER_IT             # env steps
_ADAPT_PERIOD = 50 * _STEPS_PER_IT

_CALF_JOINTS = tuple(f"{leg}_calf_joint" for leg in _LEGS)
_THIGH_CALF = tuple(f"{leg}_{j}_joint" for leg in _LEGS for j in ("thigh", "calf"))
_WHEEL_BODIES = tuple(f"{leg}_wheel" for leg in _LEGS)
_SPEED_GATE = 3.5, 4.0                  # [m/s] commanded, G3 / G5 / Y3


def get_spec_training_calf_margin() -> mujoco.MjSpec:
    """The DHAV-1W spec with every calf's extension (upper) stop moved from
    -0.86 to -0.94 rad: the training model keeps the learned push-off 0.08 rad
    short of the real stop (judge clarification #2). Module-level so the env
    cfg stays serialisable."""
    spec = get_spec()
    for name in _CALF_JOINTS:
        j = spec.joint(name)
        lo, hi = float(j.range[0]), float(j.range[1])
        assert abs(hi - _CALF_UPPER_REAL) < 1e-6, (name, lo, hi)
        j.range = [lo, _CALF_UPPER_TRAIN]
    return spec


def _ramped(key: str, inner, **params) -> dict:
    """Params of an ``adaptive_scaled`` term: ``inner(**params)`` x the phase ramp."""
    return {"_ainner": _dotted(inner), "_akey": key, **params}


def _ramped_gated(key: str, inner_path: str, v0: float, v1: float, **params) -> dict:
    """``adaptive_scaled(speed_gated(inner))``: speed-gated and ramped."""
    return {"_ainner": _dotted(xr.speed_gated), "_akey": key, "_inner": inner_path,
            "_cmd": "twist", "_v0": v0, "_v1": v1, **params}


def dhav1w_highspeed_stride3_gait_sprint5_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """gait_sprint4 + S (wheel clearance, training-only calf stop) + G (trot,
    bounce, body motion, load balance, stride regularity) + P (stance at rest,
    stop lane) + Y (yaw at speed) + C (moderate ground / motor DR)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint4_env_cfg(play=play)
    R = cfg.rewards
    ramped_keys: list[str] = []

    def add(name: str, weight: float, params: dict) -> None:
        assert name not in R, name
        R[name] = RewardTermCfg(func=xr.adaptive_scaled, weight=weight, params=params)
        ramped_keys.append(params["_akey"])

    # ================= S3: training-only calf stop =================
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, spec_fn=get_spec_training_calf_margin)

    # ================= S1: wheel clearance (always on) =================
    R["wheel_clearance"] = RewardTermCfg(
        func=xr.wheel_clearance, weight=_WHEEL_CLEARANCE_WEIGHT,
        params={"wheel_radius": 0.086, "margin": _WHEEL_CLEARANCE_MARGIN,
                "asset_cfg": SceneEntityCfg("robot", body_names=_WHEEL_BODIES, preserve_order=True)},
    )

    # ================= S4: calf stop at a fixed weight =================
    calf = R["calf_end_stop"]
    assert calf.func is xr.adaptive_scaled and calf.weight == -30.0, (calf.func, calf.weight)
    assert calf.params["_akey"] == "calf_end_stop" and calf.params["margin"] == 0.05, calf.params
    # the stop itself is 0.08 rad inward now: keep only a small margin on it
    calf.params = {**calf.params, "margin": _CALF_MARGIN}

    # ================= G1: trot =================
    trot = R["trot_gait"]
    assert trot.weight == 1.0, trot.weight
    trot.weight = _TROT_WEIGHT

    # ================= G2: landing bounce =================
    add("touchdown_bounce", _BOUNCE_WEIGHT, _ramped(
        "touchdown_bounce", xr.touchdown_bounce, sensor_name="wheels_ground_contact", command_name="twist",
        air_min=0.010, air_max=0.040, v0=3.5, v1=4.0))

    # ================= G3: body motion at speed =================
    for name, src, w in (("body_vz_run", "lin_vel_z", _BODY_VZ_RUN_WEIGHT),
                         ("body_rollpitch_run", "ang_vel_xy", _BODY_ROLLPITCH_RUN_WEIGHT)):
        inner = R[src].params["_inner"]
        assert inner.endswith(("lin_vel_z_l2", "ang_vel_xy_l2")), inner
        add(name, w, _ramped_gated(name, inner, *_SPEED_GATE))

    # ================= G4: stride period ignores bounces =================
    tc = R["touchdown_cycle"]
    assert tc.params["min_air"] == 0.02, tc.params
    tc.params = {**tc.params, "min_air": _TOUCHDOWN_MIN_AIR}

    # ================= G5: saturation fixed + load balance =================
    sat = R["leg_saturation"]
    assert sat.weight == -1.0, sat.weight
    sat.weight = _LEG_SAT_WEIGHT
    add("leg_torque_balance", _LEG_BALANCE_WEIGHT, _ramped(
        "leg_torque_balance", xr.leg_torque_balance, command_name="twist", v0=_SPEED_GATE[0], v1=_SPEED_GATE[1],
        asset_cfg=SceneEntityCfg("robot", joint_names=_THIGH_CALF, preserve_order=True)))

    # ================= G6: stride regularity =================
    add("stride_regularity", _STRIDE_REG_WEIGHT, _ramped(
        "stride_regularity", xr.stride_regularity, sensor_name="wheels_ground_contact", command_name="twist",
        min_air=0.04, alpha=0.2, v0=4.0, v1=4.5))

    # ================= G7: lighter leg smoothness at speed =================
    for name, w in (("leg_action_rate_run", _LEG_RATE_RUN_WEIGHT), ("leg_smoothness_run", _LEG_SMOOTH_RUN_WEIGHT)):
        assert R[name].weight in (-0.06, -0.03), (name, R[name].weight)
        R[name].weight = w

    # ================= P1: stance at rest =================
    add("stand_pose", _STAND_POSE_WEIGHT, _ramped(
        "stand_pose", xr.stand_pose, command_name="twist", cmd_max=0.1, level_weight=4.0,
        asset_cfg=SceneEntityCfg("robot", joint_names=_LEG_JOINTS, preserve_order=True)))

    # ================= Y2/Y3: yaw at speed =================
    yaw = R["track_ang_vel_z"].params
    add("track_yaw_run", _YAW_RUN_WEIGHT, _ramped_gated(
        "track_yaw_run", yaw["_inner"], 4.0, 4.5, command_name="twist", k=yaw["k"],
        std_min=yaw["std_min"], std_max=yaw["std_max"]))
    add("turn_outward_lean", _TURN_LEAN_WEIGHT, _ramped(
        "turn_outward_lean", xr.turn_outward_lean, command_name="twist", wz_min=0.15,
        v0=_SPEED_GATE[0], v1=_SPEED_GATE[1]))

    # ================= commands: yaw envelope, stop lane, standing share =================
    assert cfg.commands["twist"].lat_acc_max == 2.5, cfg.commands["twist"].lat_acc_max
    cfg.commands["twist"].lat_acc_max = _LAT_ACC_MAX
    if play:
        return cfg

    old = cfg.commands["twist"]
    assert type(old) is XTerraSprint3VelocityCommandCfg, type(old)
    cfg.commands["twist"] = XTerraSprint5VelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in dataclasses.fields(old)},
        rel_stop_dash=_REL_STOP_DASH, stop_after_range=_STOP_AFTER,
    )
    twist = cfg.commands["twist"]
    assert twist.rel_standing_envs == 0.15 and twist.dash_straight_frac == 0.3, \
        (twist.rel_standing_envs, twist.dash_straight_frac)
    twist.rel_standing_envs = _REL_STANDING
    twist.dash_straight_frac = _DASH_STRAIGHT_FRAC

    # ================= schedule: everything ramps in over 0-300 =================
    pb = cfg.curriculum["phase_b"]
    terms = {"calf_end_stop": {"always_on": True, "adaptive": False},
             "leg_saturation": {"adaptive": False},
             "leg_action_rate_run": {"adaptive": False},
             "leg_smoothness_run": {"adaptive": False}}
    assert set(terms) <= set(pb.params["terms"]), pb.params["terms"].keys()
    terms.update({k: {"adaptive": False} for k in ramped_keys})
    cfg.curriculum["phase_b"] = CurriculumTermCfg(
        func=xc.adaptive_penalty_weights,
        params={"terms": terms, "start_step": 0, "ramp_steps": _RAMP, "period_steps": _ADAPT_PERIOD,
                "eta": 0.0, "mult_max": 1.0},
    )

    # ================= C2: ground / motor randomisation, ramped with the rest =================
    for name, keys, end in (("wheel_contact_softness", ("timeconst_range", "rolling_range"), (_TIMECONST, _ROLLING)),
                            ("motor_strength", ("scale_range",), (_MOTOR_SCALE,))):
        ev = cfg.events[name]
        p = dict(ev.params)
        for k, e in zip(keys, end):
            p[f"{k}_end"] = e
        p["start_step"] = 0
        p["ramp_steps"] = _RAMP
        cfg.events[name] = EventTermCfg(func=ev.func, mode=ev.mode, params=p)

    # stride means are per episode
    cfg.events["stride_regularity_reset"] = EventTermCfg(func=xr.stride_regularity_reset, mode="reset")

    return cfg
