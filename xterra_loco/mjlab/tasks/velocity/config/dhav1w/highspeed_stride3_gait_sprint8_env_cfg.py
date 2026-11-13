"""dhav1w ``highspeed_stride3_gait_sprint8`` env: sprint6's hardware-safe
policy with one clean trot at 6+ m/s, a faster launch, and speed paid as
TRACKING inside an envelope the robot can reach.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint8-Dhav1w-Phase3``
(variant A, 6-frame actor) and ``...GaitSprint8Hist12...`` (variant B, 12-frame
actor: an ARCHITECTURE change, warm-started from a checkpoint extended with
``scripts/mjlab/extend_history.py --to 12``), both with
``highspeed_stride3_gait_sprint8_rl_cfg.py``. Builds on
:func:`.highspeed_stride3_gait_sprint6_env_cfg.dhav1w_highspeed_stride3_gait_sprint6_env_cfg`
(NOT sprint7: its out-of-spec terrain and full-stick lane cost medium terrain
and 0.4-1 s, CHANGES §19). Plan: project doc ``claude/sprint8-plan.md``.
Train with ``--max_delay 8`` (0-40 ms; the only self-contact left in S6
model_1999 is at 40 ms).

Measured on S6 model_1999 (eval v3): one stride template from a 4.5 to a 7.0
command (35 ms stance, 190 ms air, 4.3 Hz, flight 0.41-0.48), gallop from
4.5 m/s (diag corr 0.04-0.14 at 5-7), roll sd 2.1-2.4 deg, rear skid 0.65 m/s;
4.5 runs 5.07 and 5.0 runs 5.53 (the tracking kernel is 0.4 x cmd wide); top
6.36 but 100 m 17.6 s because 90 % of top speed takes 3.8 s (launch_accel
saturates at its default a_ref 2.0 m/s^2, exactly where the launch sits);
no termination penalty anywhere (a fall is free wherever the return is
negative).

E. SPEED AS TRACKING
E1. Forward envelope ends at 6.6 m/s (was 7.5, 1.15 above the measured
    ceiling, so half of the sprint commands meant "flat out"): dash
    (4.5, 6.6), eval dash (6.0, 6.6), cruise (4.0, 6.6), step-hi (3.5, 6.6),
    speed exam ``x_max`` 6.6, ``sprint_speed`` ``v_ceiling`` 6.6,
    ``directional_progress`` rate 7.0. ``deploy.yaml`` ``lin_vel_x`` [-1, 6.6].
E2. ``track_lin_vel_x`` kernel -> :func:`rewards.track_lin_vel_x_fixed_exp`
    (k 0.15, std 0.2-1.0, no band-adaptive widening): a 0.5 m/s miss at
    cmd 5 costs ~50 %, not 6 %.
E3. Pay moves from raw speed to hitting the command: ``track_lin_vel_x``
    1.0 -> 2.0 (x2 at speed through its ``speed_relaxed`` wrapper),
    ``sprint_speed`` 2.0 -> 1.0, ``overspeed`` -8 -> -2.
G. GAIT (the tie-breaker once speed is capped)
G1. ``trot_gait`` (scores a gallop at >= 0.9 of a trot at this cadence),
    ``diag_pair_state``, ``diag_contact_mismatch`` and ``stance_duration``
    removed; new ``diag_touchdown_sync_rate`` (+0.6, ~+2.4 / s on a perfect
    trot, paid per second of stride, not per landing).
G2. Stability terms kept at speed: ``lin_vel_z`` relax 0.9 -> 0.5,
    ``ang_vel_xy`` 0.8 -> 0.5, ``flat_orientation`` 0.5 -> 0.0;
    ``base_motion_run`` -1.5 -> -3.0 (HOUND keeps its base-motion penalty
    at 6.5 m/s and raises tracking instead).
G3. Landing: ``touchdown_rim_match`` -1.5 -> -3.0, ``wheel_brake``
    -0.01 -> -0.02 (the 0.65 m/s rear landing skid is the braking the thigh
    then absorbs, -197 W).
L. LAUNCH
L1. ``launch_accel`` ``a_ref`` 2.0 -> 5.0 (tip-back limit 7.7), weight
    1.0 -> 2.0.
L2. New ``launch_transient`` (-0.5): |cmd - v| over the first 3 s of a dash
    start.
S. STABILITY
S1. New ``fall_penalty`` (-1000 x dt = -20 per fall, ~4 s of running pay)
    on real terminations (``go2_parity_rewards.is_terminated``).
S2. ``fell_over`` 70 -> 55 deg (margin before the hardware's 70 deg cut).
S3. ``heading_hold`` -0.5 -> -1.0 (sprint7's heading terms took flat drift
    at 6 m/s from 6-8 m to under 3 m).
Kept from sprint6: real calf stop, CaT on calf / hip tuck / tilt / wheel gap,
calf target penalty, wheel clearance -60, cruise and stop lanes, terrain.

Schedule: ``diag_touchdown_sync_rate`` and ``launch_transient`` ramp in over
iterations 0-300; every term the donor trained with is on at full weight from
iteration 0; ``fall_penalty`` and the new kernel are always on.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraSprint6VelocityCommandCfg

from .highspeed_stride3_gait_sprint4_env_cfg import _STEPS_PER_IT, _dotted
from .highspeed_stride3_gait_sprint6_env_cfg import dhav1w_highspeed_stride3_gait_sprint6_env_cfg

ACTOR_HISTORY_B = 12                    # variant B [frames]
# E
_X_MAX = 6.6                            # [m/s] forward envelope
_V_CEILING = 6.6
_PROGRESS_MAX_RATE = 7.0
_DASH_RANGE = (4.5, 6.6)
_EVALDASH_RANGE = (6.0, 6.6)
_CRUISE_RANGE = (4.0, 6.6)
_STEP_RANGE_HI = (3.5, 6.6)
_TRACK_K = 0.15
_TRACK_STD = (0.2, 1.0)                 # [m/s] std clip
_TRACK_X_WEIGHT = 2.0
_SPRINT_SPEED_WEIGHT = 1.0
_OVERSPEED_WEIGHT = -2.0
# G
_SYNC_RATE_WEIGHT = 0.6
_RELAX = {"lin_vel_z": 0.5, "ang_vel_xy": 0.5, "flat_orientation": 0.0}
_BASE_MOTION_WEIGHT = -3.0
_RIM_MATCH_WEIGHT = -3.0
_WHEEL_BRAKE_WEIGHT = -0.02
_GONE = ("trot_gait", "diag_pair_state", "diag_contact_mismatch", "stance_duration")
# L
_LAUNCH_A_REF = 5.0                     # [m/s^2]
_LAUNCH_WEIGHT = 2.0
_LAUNCH_TRANSIENT_WEIGHT = -0.5
_LAUNCH_TRANSIENT_WINDOW = 3.0          # [s]
# S
_FALL_WEIGHT = -1000.0                  # x dt 0.02 = -20 per fall
_FALL_ANGLE_DEG = 55.0
_HEADING_HOLD_WEIGHT = -1.0
# schedule
_RAMP = 300 * _STEPS_PER_IT
_ADAPT_PERIOD = 50 * _STEPS_PER_IT


def dhav1w_highspeed_stride3_gait_sprint8_env_cfg(play: bool = False, history: int | None = None) -> ManagerBasedRlEnvCfg:
    """gait_sprint6 + E (envelope, tracking kernel, pay) + G (per-second trot
    reward, stability at speed, landing) + L (launch) + S (fall penalty, tilt
    cut, heading). ``history`` sets the actor history length (variant B)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint6_env_cfg(play=play)
    R = cfg.rewards
    new_keys: list[str] = []

    def add(name: str, weight: float, inner, **params) -> None:
        assert name not in R, name
        R[name] = RewardTermCfg(func=xr.adaptive_scaled, weight=weight,
                                params={"_ainner": _dotted(inner), "_akey": name, **params})
        new_keys.append(name)

    def set_weight(name: str, old: float, new: float) -> None:
        assert R[name].weight == old, (name, R[name].weight)
        R[name].weight = new

    # ================= history (variant B) =================
    if history is not None:
        cfg.observations["actor"].history_length = int(history)

    # ================= E2 / E3: speed as tracking =================
    tx = R["track_lin_vel_x"]
    assert tx.params["_inner"].endswith("track_lin_vel_x_percmd_exp"), tx.params
    assert tx.params["_relax"] == -1.0, tx.params
    tx.params = {**tx.params, "_inner": _dotted(xr.track_lin_vel_x_fixed_exp),
                 "k": _TRACK_K, "std_min": _TRACK_STD[0], "std_max": _TRACK_STD[1]}
    set_weight("track_lin_vel_x", 1.0, _TRACK_X_WEIGHT)
    set_weight("sprint_speed", 2.0, _SPRINT_SPEED_WEIGHT)
    sp = R["sprint_speed"]
    assert sp.params["v_ceiling"] == 7.5, sp.params
    sp.params = {**sp.params, "v_ceiling": _V_CEILING}
    set_weight("overspeed", -8.0, _OVERSPEED_WEIGHT)
    prog = R["directional_progress"]
    assert prog.params["max_progress_rate"] == 8.0, prog.params
    prog.params = {**prog.params, "max_progress_rate": _PROGRESS_MAX_RATE}

    # ================= G1: the trot reward =================
    for gone in _GONE:
        assert gone in R, gone
        R.pop(gone)
    add("diag_touchdown_sync_rate", _SYNC_RATE_WEIGHT, xr.diag_touchdown_sync_rate,
        sensor_name="wheels_ground_contact", command_name="twist", tol=0.015, v0=3.5, v1=4.0)

    # ================= G2: stability kept at speed =================
    for name, relax in _RELAX.items():
        term = R[name]
        assert "_relax" in term.params, (name, term.params)
        term.params = {**term.params, "_relax": relax}
    set_weight("base_motion_run", -1.5, _BASE_MOTION_WEIGHT)

    # ================= G3: landing =================
    set_weight("touchdown_rim_match", -1.5, _RIM_MATCH_WEIGHT)
    set_weight("wheel_brake", -1.0e-2, _WHEEL_BRAKE_WEIGHT)

    # ================= L: launch =================
    la = R["launch_accel"]
    assert la.func is xr.launch_accel and "a_ref" not in la.params, (la.func, la.params)
    la.params = {**la.params, "a_ref": _LAUNCH_A_REF}
    set_weight("launch_accel", 1.0, _LAUNCH_WEIGHT)
    add("launch_transient", _LAUNCH_TRANSIENT_WEIGHT, xr.launch_transient,
        command_name="twist", window_s=_LAUNCH_TRANSIENT_WINDOW, cmd_min=2.0)

    # ================= S: falls, tilt cut, heading =================
    assert "fall_penalty" not in R
    R["fall_penalty"] = RewardTermCfg(func=gr.is_terminated, weight=_FALL_WEIGHT, params={})
    fo = cfg.terminations["fell_over"]
    assert abs(fo.params["limit_angle"] - math.radians(70.0)) < 1e-6, fo.params
    fo.params = {**fo.params, "limit_angle": math.radians(_FALL_ANGLE_DEG)}
    set_weight("heading_hold", -0.5, _HEADING_HOLD_WEIGHT)

    if play:
        return cfg

    # ================= E1: the envelope =================
    twist = cfg.commands["twist"]
    assert type(twist) is XTerraSprint6VelocityCommandCfg, type(twist)
    assert twist.dash_range == (4.5, 7.5) and twist.evaldash_range == (6.0, 7.5), \
        (twist.dash_range, twist.evaldash_range)
    assert twist.cruise_range == (4.0, 7.0) and twist.step_range_hi == (3.5, 7.0), \
        (twist.cruise_range, twist.step_range_hi)
    twist.dash_range = _DASH_RANGE
    twist.evaldash_range = _EVALDASH_RANGE
    twist.cruise_range = _CRUISE_RANGE
    twist.step_range_hi = _STEP_RANGE_HI
    speed = cfg.curriculum["speed_levels"]
    assert speed.params.get("x_max") == 7.5, speed.params.get("x_max")
    speed.params = {**speed.params, "x_max": _X_MAX}

    # ================= schedule =================
    pb = cfg.curriculum["phase_b"]
    terms = {k: {"always_on": True, "adaptive": False} for k in pb.params["terms"] if k not in _GONE}
    terms.update({k: {"adaptive": False} for k in new_keys})
    cfg.curriculum["phase_b"] = CurriculumTermCfg(
        func=xc.adaptive_penalty_weights,
        params={"terms": terms, "start_step": 0, "ramp_steps": _RAMP, "period_steps": _ADAPT_PERIOD,
                "eta": 0.0, "mult_max": 1.0},
    )
    return cfg


def dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Variant B: sprint8 with a 12-frame actor history (240 ms, a full stride
    at 4.3 Hz; 6 frames saw half of one). Warm start from a checkpoint
    extended with ``scripts/mjlab/extend_history.py --to 12``."""
    return dhav1w_highspeed_stride3_gait_sprint8_env_cfg(play=play, history=ACTOR_HISTORY_B)
