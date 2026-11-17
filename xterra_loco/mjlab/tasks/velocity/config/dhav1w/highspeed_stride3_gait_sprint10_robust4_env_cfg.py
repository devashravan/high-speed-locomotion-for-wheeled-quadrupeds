"""dhav1w ``highspeed_stride3_gait_sprint10_robust4`` env (Robust4): Robust3
aimed at the one in-spec failure left in Deva's sweep. Warm start Robust3
``model_1499`` (75/93 at 7.5 m/s; groups B / D / F / G pass, E fails one
fall + short wheel brushes, C circles).

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust4-Dhav1w-Phase3``
(teacher anchor, ``highspeed_stride3_gait_sprint10_robust_rl_cfg.py``).
Builds on :func:`.highspeed_stride3_gait_sprint10_robust3_env_cfg.dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg`.
Motor constants, kp / kd, action scales, joint limits, actor observations
and the deploy contract are untouched. Reasons: project doc
``claude/robust3-speedx-results.md``.

Deva C (10 kg, whole-robot COM at y +-7 cm or the corner, straight dash at
the deploy limit, no heading control): every Robust3 checkpoint circles
(vx_mean ~5 m/s, 1-12 m along the track, lateral 39-47 m). The gyro sees
that yaw rate easily, so it is training coverage:

P. PAYLOAD LANE AT FULL SEVERITY FROM THE START. The lane's base ranges are
   set to its hard ranges (5-10 kg, full COM box, 60 % corners, 10 % empty,
   +-4 N.m yaw moments), so the severity gate no longer decides whether the
   sweep's case is ever seen. All-env payload 5-11 kg at 0.6 of the box ->
   5-10 kg (judge cap) at 0.8 of the box.
S. STRAIGHT DASHES 15 % -> 50 %. ``line_drift`` and ``heading_hold`` pay only
   on straight commands, and every dash in Deva's sweep is straight.
H. ``line_drift`` -1 -> -2 (x3 on the payload lane as before).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .highspeed_stride3_gait_sprint10_robust3_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg

# P
_PAYLOAD_MASS = (5.0, 10.0)
_ALL_COM_SCALE_OLD, _ALL_COM_SCALE = 0.6, 0.8
_COM_BOX = ((-0.07, 0.07), (-0.07, 0.07), (0.0, 0.14))
# S
_STRAIGHT_OLD, _STRAIGHT = 0.15, 0.5
# H
_LINE_OLD, _LINE = -1.0, -2.0


def dhav1w_highspeed_stride3_gait_sprint10_robust4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg(play=play)
    if play:
        return cfg
    E = cfg.events

    # ================= P: payload lane at its hard end =================
    pl = E["lane_payload"]
    p = pl.params
    pl.params = {**p, "mass_range": p["mass_range_hard"], "com_scale": p["com_scale_hard"],
                 "corner_frac": p["corner_frac_hard"], "zero_frac": p["zero_frac_hard"]}
    ym = E["yaw_moment"]
    ym.params = {**ym.params, "torque_range": ym.params["torque_range_hard"]}

    # ================= P: all-env payload =================
    ap = E["payload"].params
    assert abs(ap["shift_y"][1] - 0.07 * _ALL_COM_SCALE_OLD) < 1e-6, ap
    E["payload"].params = {**ap, "mass_range": _PAYLOAD_MASS,
                           "shift_x": tuple(v * _ALL_COM_SCALE for v in _COM_BOX[0]),
                           "shift_y": tuple(v * _ALL_COM_SCALE for v in _COM_BOX[1]),
                           "shift_z": tuple(v * _ALL_COM_SCALE for v in _COM_BOX[2])}

    # ================= S: straight dashes =================
    tw = cfg.commands["twist"]
    assert tw.dash_straight_frac == _STRAIGHT_OLD, tw.dash_straight_frac
    tw.dash_straight_frac = _STRAIGHT

    # ================= H: line_drift weight =================
    ld = cfg.rewards["line_drift"]
    assert ld.weight == _LINE_OLD, ld.weight
    ld.weight = _LINE
    return cfg
