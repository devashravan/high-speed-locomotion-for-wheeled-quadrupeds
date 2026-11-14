"""dhav1w ``highspeed_stride3_gait_sprint10`` env: Sprint9's robust policy taught
to hold its heading against an off-centre payload, to keep its wheels apart
on uneven ground, and to run faster.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10-Dhav1w-Phase3``
(base), ``...Sprint10Spread...`` (spread default pose) and ``...Sprint10Gap...``
(stronger wheel-gap constraint), all 12-frame actors with
``highspeed_stride3_gait_sprint10_rl_cfg.py``. Warm start from the best
Sprint9 checkpoint (Spread: through ``scripts/mjlab/shift_default_pose.py
--to spread``). Builds on
:func:`.highspeed_stride3_gait_sprint9_env_cfg.dhav1w_highspeed_stride3_gait_sprint9_env_cfg`.
Reasons: repo ``docs/doc.md`` section 35.

Sprint9 ``model_2999`` in the hidden-check stand-in at 5.5 m/s, 10 seeds per case
(``analysis/hidden_gate/s9_2999``): 10/10 on slam, brake, pushes, turns, slalom,
mu 0.4 / 1.2, stand; grass 7/10, rough 4/10, blocks 4/10 (11 of those 15
failures are SAME-SIDE wheel contacts, FL-RL / FR-RR); payload 10 / 15 kg at a
whole-robot COM corner 0/20 (7 falls, 13 did not finish). Diagnosis of the
payload runs: the robot rolls 6-14 deg toward the loaded side and yaws toward
it at 0.2-0.3 rad/s against the driver's stick (one run commanded -0.5 rad/s
and turned +0.2), curves and, once the curve is tight, falls over sideways.

H. HEADING AGAINST A PAYLOAD
H1. Steady yaw disturbance (``yaw_moment``) +-1.5 -> +-4.0 N.m, zero share
    0.3 -> 0.2: a 7 cm lateral COM loads one side ~2:1, and the rolling drag of
    the loaded wheels turns the robot with an estimated 2-3 N.m.
H2. ``heading_hold`` -1.0 -> -2.5; heading-hold dashes 0.25 -> 0.45 of the dash
    episodes: the driver's line is held with the stick, so the stick must win.
H3. Payload corners 0.3 -> 0.5 of the payload envs; the COM box starts at 0.75
    of full size and reaches it at iteration 300 (the donor already trained at
    full size).
S. SPEED
S1. The envelope top measures the speed of light (<= 2 kg), grippy (mu >= 0.5)
    robots only (Sprint9's 10 kg / mu 0.25 sample read 4.1-4.7 m/s while the
    nominal robot ran 6.1, so the top never left 6.9); margin 0.6 -> 0.5.
G. WHEEL GAP (variant Gap only)
G1. CaT wheel-gap margin 0.03 -> 0.06 m (rim to rim), look-ahead 0.04 -> 0.06 s;
    ``self_collision`` -3 -> -10.
P. SPREAD POSE (variant Spread only)
P1. Default pose with the front wheels 2 cm forward and the rear wheels 4 cm
    back at the same height (FK of dhav1w.xml): FL/FR (0.5912, -1.4343),
    RL/RR (0.9389, -1.2977). Same-side wheel centres 0.537 -> 0.597 m apart;
    the rear wheels' lever arm to the COM 0.277 -> 0.317 m (less hind-limb load
    at speed: Lan et al., Biomimetics 2026, 11, 565). Nominal height
    unchanged (0.4405 m); rear calf 0.36 rad from the -0.94 training stop.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg

from .highspeed_stride3_gait_sprint9_env_cfg import dhav1w_highspeed_stride3_gait_sprint9_env_cfg

# H
_YAW_MOMENT = (-4.0, 4.0)               # [N.m]
_YAW_ZERO_FRAC = 0.2
_HEADING_HOLD_WEIGHT = -2.5
_DASH_HEADING_FRAC = 0.45
_PAYLOAD_CORNER_FRAC = 0.5
_PAYLOAD_SEVERITY_START = 0.75
_PAYLOAD_RAMP_IT = 300
# S
_ENVELOPE_MARGIN = 0.5
_ENVELOPE_MAX_PAYLOAD = 2.0             # [kg]
_ENVELOPE_MIN_FRICTION = 0.5
# G
_GAP_MARGIN = 0.06                      # [m]
_GAP_LOOKAHEAD = 0.06                   # [s]
_SELF_COLLISION_WEIGHT = -10.0
# P
SPREAD_POSE = {"FL": (0.5912, -1.4343), "FR": (0.5912, -1.4343),
               "RL": (0.9389, -1.2977), "RR": (0.9389, -1.2977)}   # (thigh, calf) [rad]
SPREAD_NOMINAL_HEIGHT = 0.44049         # [m] unchanged: wheels at the nominal height


def dhav1w_highspeed_stride3_gait_sprint10_env_cfg(play: bool = False, variant: str = "base") -> ManagerBasedRlEnvCfg:
    """Sprint9 (12 frames) + H (heading against a payload) + S (envelope
    measured on nominal robots); ``variant`` "gap" adds G, "spread" adds P."""
    assert variant in ("base", "gap", "spread"), variant
    cfg = dhav1w_highspeed_stride3_gait_sprint9_env_cfg(play=play)
    R = cfg.rewards

    # ================= H2: heading =================
    assert R["heading_hold"].weight == -1.0, R["heading_hold"].weight
    R["heading_hold"].weight = _HEADING_HOLD_WEIGHT

    # ================= G: wheel gap =================
    if variant == "gap":
        cat = cfg.observations["cat"].terms["cat_delta"]
        assert cat.params["wheel_gap_margin"] == 0.03 and cat.params["wheel_gap_lookahead"] == 0.04, cat.params
        cat.params = {**cat.params, "wheel_gap_margin": _GAP_MARGIN, "wheel_gap_lookahead": _GAP_LOOKAHEAD}
        assert R["self_collision"].weight == -3.0, R["self_collision"].weight
        R["self_collision"].weight = _SELF_COLLISION_WEIGHT

    # ================= P: spread pose =================
    if variant == "spread":
        robot = cfg.scene.entities["robot"]
        jp = dict(robot.init_state.joint_pos)
        for leg, (thigh, calf) in SPREAD_POSE.items():
            jp[f"{leg}_thigh_joint"] = thigh
            jp[f"{leg}_calf_joint"] = calf
        cfg.scene.entities["robot"] = dataclasses.replace(
            robot, init_state=dataclasses.replace(robot.init_state, joint_pos=jp))
        assert abs(cfg.commands["base_pose"].default_height - SPREAD_NOMINAL_HEIGHT) < 1e-4

    if play:
        return cfg

    # ================= H1: yaw disturbance =================
    ym = cfg.events["yaw_moment"]
    assert tuple(ym.params["torque_range"]) == (-1.5, 1.5), ym.params
    ym.params = {**ym.params, "torque_range": _YAW_MOMENT, "zero_frac": _YAW_ZERO_FRAC}

    # ================= H2: heading-hold dashes =================
    twist = cfg.commands["twist"]
    assert twist.dash_heading_frac == 0.25, twist.dash_heading_frac
    twist.dash_heading_frac = _DASH_HEADING_FRAC

    # ================= H3: payload corners, short ramp =================
    pl = cfg.events["payload"]
    steps_per_it = pl.params["ramp_steps"] // 1000
    pl.params = {**pl.params, "corner_frac": _PAYLOAD_CORNER_FRAC, "severity_start": _PAYLOAD_SEVERITY_START,
                 "ramp_steps": _PAYLOAD_RAMP_IT * steps_per_it}

    # ================= S1: envelope on nominal robots =================
    env_ = cfg.curriculum["speed_envelope"]
    env_.params = {**env_.params, "margin": _ENVELOPE_MARGIN, "max_payload_kg": _ENVELOPE_MAX_PAYLOAD,
                   "min_friction": _ENVELOPE_MIN_FRICTION}
    return cfg


def dhav1w_highspeed_stride3_gait_sprint10_gap_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_highspeed_stride3_gait_sprint10_env_cfg(play=play, variant="gap")


def dhav1w_highspeed_stride3_gait_sprint10_spread_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Warm start from a checkpoint moved with ``shift_default_pose.py --to spread``."""
    return dhav1w_highspeed_stride3_gait_sprint10_env_cfg(play=play, variant="spread")
