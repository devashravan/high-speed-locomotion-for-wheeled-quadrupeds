"""dhav1w ``highspeed_stride3_gait_sprint4`` env: ``highspeed_stride3_gait_sprint3``
past its 6.0 m/s plateau with longer strides (phase A), then made hardware-safe
and grass-robust in the same run (phase B).

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint4-Dhav1w-Phase3``
(``highspeed_stride3_gait_sprint4_rl_cfg.py``). Same actor / critic observations,
actions, network and deploy contract as gait_sprint3: gait_sprint3 ``model_1500``
warm-starts as is. Builds on
:func:`.highspeed_stride3_gait_sprint3_env_cfg.dhav1w_highspeed_stride3_gait_sprint3_env_cfg`.
Plan and measurements: project doc ``claude/sprint4-plan.md``.

Measured on gait_sprint3 model_1500 (100 m dash at a 6.5 command): it holds
exactly 6.00 m/s; ``sprint_speed`` pays nothing above ``v_ceiling`` 6.0;
strides at 5.1 Hz per wheel with ~35 ms stances; stance rim speed is pinned at
2.84-3.0 m/s by the loaded wheel's torque balance, the legs add a 2.3-2.5 m/s
stroke and the wheels skid forward (brake) by 0.5 m/s; calves at 85 % of their
no-load speed, thighs at 31 %; the thighs do 197 W of NEGATIVE work (braking).

PHASE A (from iteration 0): unlock speed, propel efficiently
A1. ``sprint_speed`` ``v_ceiling`` 6.0 -> 7.5.
A2. Speed exam ``x_max`` 6.5 -> 7.5; eval dashes U(5.5, 6.5) -> U(6.0, 7.5);
    dashes 4.5-6.5 -> 4.5-7.5; full-launch step starts 3.5-6.5 -> 3.5-7.0.
    (``directional_progress`` max rate 7.0 -> 8.0 to stay above x_max.)
A3. ``stance_stroke`` ``s_max`` 3.0 -> 4.5 m/s: 7 m/s without skid needs a
    ~4.2 m/s stroke (thigh ~11.6 rad/s, 61 % of no-load, ~15.6 N.m left).
A4. ``wheel_brake`` -3e-3 -> -1e-2 (the 0.5 m/s stance skid).
A5. New ``touchdown_cycle`` (-0.3, :func:`rewards.touchdown_cycle_excess`):
    per touchdown, the shortfall of the stride period below 1 / 4.2 Hz,
    speed-gated: speed from stride length, not cadence.

PHASE B (ramped in over iterations 800-1200, then held; one curriculum term,
``phase_b`` = :func:`curriculums.adaptive_penalty_weights`)
B1. ``calf_end_stop`` (-30, always on) gets a dual-ascent multiplier (target:
    20 % of its rate at the phase start, up to x10); new ``leg_saturation``
    (-1.0 x ramp x dual, target 60 %, :func:`rewards.leg_torque_saturation`,
    cruise only). Lagrangian-style weights, no terminations (CaT stalled).
B2. Leg action-rate / smoothness at speed restored: the existing terms are
    relaxed by 0.8 at speed; new ``leg_action_rate_run`` (-0.06) and
    ``leg_smoothness_run`` (-0.03), speed-gated, ramped in (dash jitter
    0.12-0.30 in gait_sprint3).
B3. Ground / motor randomisation widened over the same ramp: rolling
    0.005-0.015 -> 0.005-0.025 m, contact time constant 0.02-0.03 -> 0.02-0.04 s,
    motor strength x0.9-1.1 -> x0.85-1.1.

Unchanged: everything else in gait_sprint3 (energy bonus, eval-dash metric,
std unfreeze, mirror actor, evaluator contact, pushes, payload, terrain).
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraSprint3VelocityCommandCfg

from .highspeed_stride3_gait_sprint3_env_cfg import dhav1w_highspeed_stride3_gait_sprint3_env_cfg
from .new_env_cfg import _LEGS

_STEPS_PER_IT = 24                      # num_steps_per_env (rl cfg)
# Phase A
_V_CEILING = 7.5                        # [m/s]
_X_MAX = 7.5
_PROGRESS_MAX_RATE = 8.0
_EVALDASH_RANGE = (6.0, 7.5)
_DASH_RANGE = (4.5, 7.5)
_STEP_RANGE_HI = (3.5, 7.0)
_STROKE_MAX = 4.5                       # [m/s]
_WHEEL_BRAKE_WEIGHT = -1.0e-2
_TOUCHDOWN_CYCLE_WEIGHT = -0.3
_F_MAX = 4.2                            # [Hz] per wheel
# Phase B
_PHASE_B_START = 800 * _STEPS_PER_IT    # env steps
_PHASE_B_RAMP = 400 * _STEPS_PER_IT
_ADAPT_PERIOD = 50 * _STEPS_PER_IT
_ADAPT_ETA = 0.2
_ADAPT_MULT_MAX = 10.0
_LEG_SAT_WEIGHT = -1.0
_LEG_RATE_RUN_WEIGHT = -0.06
_LEG_SMOOTH_RUN_WEIGHT = -0.03
_ROLLING_END = (0.005, 0.025)           # [m]
_TIMECONST_END = (0.02, 0.04)           # [s]
_MOTOR_SCALE_END = (0.85, 1.1)

_LEG_JOINTS = tuple(f"{leg}_{j}_joint" for leg in _LEGS for j in ("hip", "thigh", "calf"))


def _dotted(fn) -> str:
    return f"{fn.__module__}.{fn.__qualname__}"


def dhav1w_highspeed_stride3_gait_sprint4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """gait_sprint3 + phase A (speed ceilings lifted, stroke cap 4.5, 3.3x wheel
    brake, stride-period penalty) + phase B (adaptive calf / saturation weights,
    leg smoothness at speed, wider ground and motor randomisation)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint3_env_cfg(play=play)
    R = cfg.rewards

    # ================= A1: pay speed up to 7.5 m/s =================
    sp = R["sprint_speed"]
    assert sp.params.get("v_ceiling") == 6.0, sp.params
    sp.params = {**sp.params, "v_ceiling": _V_CEILING}
    prog = R["directional_progress"]
    assert prog.params["max_progress_rate"] == 7.0, prog.params
    prog.params = {**prog.params, "max_progress_rate": _PROGRESS_MAX_RATE}

    # ================= A3: stroke cap =================
    st = R["stance_stroke"]
    assert st.params.get("s_max") == 3.0, st.params
    st.params = {**st.params, "s_max": _STROKE_MAX}

    # ================= A4: stance skid =================
    assert R["wheel_brake"].weight == -3.0e-3, R["wheel_brake"].weight
    R["wheel_brake"].weight = _WHEEL_BRAKE_WEIGHT

    # ================= A5: stride period =================
    R["touchdown_cycle"] = RewardTermCfg(
        func=xr.touchdown_cycle_excess, weight=_TOUCHDOWN_CYCLE_WEIGHT,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                "f_max": _F_MAX, "min_air": 0.02, "v0": 3.0, "v1": 3.5},
    )

    # ================= B1: adaptive calf stop + leg saturation =================
    calf = R["calf_end_stop"]
    assert calf.func is xr.joint_end_stop and calf.weight == -30.0, (calf.func, calf.weight)
    R["calf_end_stop"] = RewardTermCfg(
        func=xr.adaptive_scaled, weight=calf.weight,
        params={"_ainner": _dotted(xr.joint_end_stop), "_akey": "calf_end_stop", **calf.params},
    )
    R["leg_saturation"] = RewardTermCfg(
        func=xr.adaptive_scaled, weight=_LEG_SAT_WEIGHT,
        params={"_ainner": _dotted(xr.leg_torque_saturation), "_akey": "leg_saturation",
                "command_name": "twist", "cmd_min": 3.5, "cruise_frac": 0.8, "tol": 0.05,
                "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINTS, preserve_order=True)},
    )

    # ================= B2: leg smoothness at speed =================
    for new, old, w in (("leg_action_rate_run", "action_rate", _LEG_RATE_RUN_WEIGHT),
                        ("leg_smoothness_run", "smoothness", _LEG_SMOOTH_RUN_WEIGHT)):
        p = R[old].params
        assert p.get("_relax") == 0.8, (old, p)
        names = p["action_term_names"]
        R[new] = RewardTermCfg(
            func=xr.adaptive_scaled, weight=w,
            params={"_ainner": _dotted(xr.speed_gated), "_akey": new, "_inner": p["_inner"],
                    "_cmd": "twist", "_v0": 3.0, "_v1": 3.5, "action_term_names": names},
        )

    if play:
        return cfg

    # ================= A2: speed exam and command ranges =================
    speed = cfg.curriculum["speed_levels"]
    assert speed.params.get("x_max") == 6.5, speed.params.get("x_max")
    speed.params = {**speed.params, "x_max": _X_MAX}
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraSprint3VelocityCommandCfg), type(twist)
    assert twist.evaldash_range == (5.5, 6.5) and twist.dash_range == (4.5, 6.5), \
        (twist.evaldash_range, twist.dash_range)
    assert twist.step_range_hi == (3.5, 6.5), twist.step_range_hi
    twist.evaldash_range = _EVALDASH_RANGE
    twist.dash_range = _DASH_RANGE
    twist.step_range_hi = _STEP_RANGE_HI

    # ================= B: phase schedule + dual ascent =================
    cfg.curriculum["phase_b"] = CurriculumTermCfg(
        func=xc.adaptive_penalty_weights,
        params={"terms": {"calf_end_stop": {"always_on": True, "target_frac": 0.2},
                          "leg_saturation": {"target_frac": 0.6},
                          "leg_action_rate_run": {"adaptive": False},
                          "leg_smoothness_run": {"adaptive": False}},
                "start_step": _PHASE_B_START, "ramp_steps": _PHASE_B_RAMP,
                "period_steps": _ADAPT_PERIOD, "eta": _ADAPT_ETA, "mult_max": _ADAPT_MULT_MAX},
    )

    # ================= B3: ground and motor randomisation widen in phase B =================
    soft = cfg.events["wheel_contact_softness"]
    assert soft.func is xdr.wheel_contact_softness, soft.func
    cfg.events["wheel_contact_softness"] = EventTermCfg(
        func=xdr.scheduled_wheel_contact_softness, mode=soft.mode,
        params={**soft.params, "timeconst_range_end": _TIMECONST_END,
                "rolling_range_end": _ROLLING_END,
                "start_step": _PHASE_B_START, "ramp_steps": _PHASE_B_RAMP},
    )
    mot = cfg.events["motor_strength"]
    assert mot.func is xdr.motor_strength_scale, mot.func
    cfg.events["motor_strength"] = EventTermCfg(
        func=xdr.scheduled_motor_strength_scale, mode=mot.mode,
        params={**mot.params, "scale_range_end": _MOTOR_SCALE_END,
                "start_step": _PHASE_B_START, "ramp_steps": _PHASE_B_RAMP},
    )

    return cfg
