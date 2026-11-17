"""dhav1w ``highspeed_stride3_gait_sprint10_robust3`` env (Robust3): Robust2
plus the in-spec failures of Deva's sweep that Robust2 does not train.
Warm start from Robust7.7 (Q1) ``model_1300``, like Robust2.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3-Dhav1w-Phase3``
(teacher anchor, ``highspeed_stride3_gait_sprint10_robust_rl_cfg.py``).
Builds on :func:`.highspeed_stride3_gait_sprint10_robust2_env_cfg.dhav1w_highspeed_stride3_gait_sprint10_robust2_env_cfg`.
Motor constants, kp / kd, action scales, joint limits, actor observations
and the deploy contract are untouched. Reasons: project doc
``claude/logic-audit-17nov.md``.

S. STEPS AT SPEED. Robust7.7 / Robust2 cap the stick at 2 m/s on the curb
   columns and keep them out of ``dash_terrains``, so a 4-12 cm riser was
   never met above 2 m/s. Deva's E ``step_10cm`` runs at the deploy limit
   (Q1 400 falls on it in every seed at 7.5 and 7.0). Here the curb columns
   lose the stick cap, join the dashes (forward range follows the speed
   envelope, like the rough columns), and get a reward-side cap that starts
   at 3 m/s and is raised by ``target_caps`` on their own fall share. Curb
   columns 0.05 -> 0.08 each, flat 0.68 -> 0.62.
H. HOLD THE LINE. The hidden sim has no heading control (judge, 16 Nov);
   Q1 400 circles with a sideways / corner 10 kg payload. ``heading_hold``
   saturated at 0.5 rad, so circling cost a constant; ``max_err`` -> pi.
   New ``line_drift`` (-1.0): lateral distance from the commanded straight
   line, clipped at 2 m. Both x3 on the payload lane.
L. GENTLER LAUNCH. ``launch_accel`` 4.0 -> 1.5: Q1 400's in-spec falls
   happen ~2.5 s / 8 m after a standing start, while it is still pushing
   for maximum acceleration onto the first feature.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .highspeed_stride3_gait_sprint10_robust_env_cfg import PAYLOAD, _wrap_lane_scaled
from .highspeed_stride3_gait_sprint10_robust2_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_robust2_env_cfg

# S
_CURBS = ("curbs", "curbs_inv")
_TERRAIN = {"flat": 0.62, "random_rough": 0.14, "obstacles": 0.08, "curbs": 0.08, "curbs_inv": 0.08}
_CURB_DASH_LO = 4.5                           # [m/s] dash forward range floor on curbs
_CURB_TARGET_CAP = (3.0, 9.0)                 # [m/s] reward-side cap: start, max
# H
_HEADING_MAX_ERR = 3.14159
_LINE_WEIGHT = -1.0
_PAYLOAD_LINE_SCALE = 3.0
# L
_LAUNCH_ACCEL_OLD, _LAUNCH_ACCEL = 4.0, 1.5


def dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust2_env_cfg(play=play)

    # ================= S: terrain proportions =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        assert set(gen.sub_terrains) == set(_TERRAIN), sorted(gen.sub_terrains)
        for name, p in _TERRAIN.items():
            gen.sub_terrains[name].proportion = p

    if play:
        return cfg

    R = cfg.rewards

    # ================= S: curbs at the full stick =================
    twist = cfg.commands["twist"]
    caps = dict(twist.terrain_speed_caps or {})
    for c in _CURBS:
        assert caps.pop(c, None) == 2.0, twist.terrain_speed_caps
    twist.terrain_speed_caps = caps
    assert not set(_CURBS) & set(twist.dash_terrains), twist.dash_terrains
    twist.dash_terrains = (*twist.dash_terrains, *_CURBS)
    hi = float(twist.dash_range[1])
    twist.dash_terrain_ranges = {**(twist.dash_terrain_ranges or {}),
                                 **{c: (_CURB_DASH_LO, hi) for c in _CURBS}}
    env_ = cfg.curriculum["speed_envelope"]
    env_.params = {**env_.params, "rough_columns": (*env_.params["rough_columns"], *_CURBS)}
    tgt = cfg.commands["twist_target"]
    assert not set(_CURBS) & set(tgt.caps), tgt.caps
    tgt.caps = {**tgt.caps, **{c: _CURB_TARGET_CAP for c in _CURBS}}

    # ================= H: hold the line =================
    hh = R["heading_hold"]
    hh.params = {**hh.params, "max_err": _HEADING_MAX_ERR}
    _wrap_lane_scaled(hh, (PAYLOAD,), _PAYLOAD_LINE_SCALE)
    R["line_drift"] = RewardTermCfg(func=xr.line_drift, weight=_LINE_WEIGHT,
                                    params={"command_name": "twist", "wz_max": 0.05, "v_min": 0.5,
                                            "max_dist": 2.0})
    _wrap_lane_scaled(R["line_drift"], (PAYLOAD,), _PAYLOAD_LINE_SCALE)

    # ================= L: gentler launch =================
    la = R["launch_accel"]
    assert la.weight == _LAUNCH_ACCEL_OLD, la.weight
    la.weight = _LAUNCH_ACCEL
    return cfg
