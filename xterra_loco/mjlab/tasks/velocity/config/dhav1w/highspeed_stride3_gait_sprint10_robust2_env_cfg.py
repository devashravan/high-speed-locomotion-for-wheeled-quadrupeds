"""dhav1w ``highspeed_stride3_gait_sprint10_robust2`` env (Robust2): Robust7.7
with the lane curriculum that actually hardens, rough ground to 10 cm, and the
payload capped at the judge's 10 kg. Warm start from Robust7.7 (Q1)
``model_1300`` (held 7.74 m/s; stand-in 7/42 failed: payload10 3/3,
payload15 3/3, rough 1/3; blocks at 7.5 m/s fixed).

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust2-Dhav1w-Phase3``
(teacher anchor, ``highspeed_stride3_gait_sprint10_robust_rl_cfg.py``).
Builds on :func:`.highspeed_stride3_gait_sprint10_robust_env_cfg.dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg`.
Motor constants, kp / kd, action scales, joint limits, actor observations
and the deploy contract are untouched. Reasons: repo ``docs/doc.md``
sections 52 and 55.

G. GATE RELATIVE TO THE SPEED LANE. Robust7.7's lanes never left severity 0:
   a lane hardened only at <= 8 % falls, and every lane of the Speed6 world
   ends 25-40 % of its episodes in a termination. ``robust_lanes`` now
   compares each lane with the speed lane in the same window: severity +0.1
   at <= ref + 5 points, -0.1 above ref + 15 points; caps +0.25 at
   <= ref + 3 points (and speed ratio >= 0.85), -0.25 above ref + 10 points.
   Severities start at 0.3 (Robust7.7's iteration-1300 policy already
   handles that much).
R. ROUGH TO 10 CM. The random-rough column's noise 0.005-0.05 m (fixed since
   the speed probe) -> 0.005-0.10 m scaled with the row difficulty (flat at
   row 0, 10 cm on the hardest row): the stand-in runs 10 cm rough and
   6-10 cm blocks at 7.5 m/s.
P. PAYLOAD LANE TO THE JUDGE'S CAP. Hard end 0-15 kg -> 5-10 kg (judge,
   16 Nov: the payload cap is 10 kg), full COM box, corners 0.5 -> 0.6. The
   all-env Speed6 payload (5-11 kg at 0.6 of the box) is unchanged.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .highspeed_stride3_gait_sprint10_robust_env_cfg import (
    SPEED,
    dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg,
)

# G
_REF = {"ref_lane": SPEED, "sev_start": 0.3, "sev_fall_up": 0.05, "sev_fall_down": 0.15,
        "cap_fall_up": 0.03, "cap_fall_down": 0.10}
# R
_ROUGH_NOISE = (0.005, 0.10)
# P
_PAYLOAD_MASS_HARD = (5.0, 10.0)
_CORNER_HARD = 0.6


def dhav1w_highspeed_stride3_gait_sprint10_robust2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg(play=play)

    # ================= R: rough to 10 cm by row =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        rough = gen.sub_terrains["random_rough"]
        assert tuple(rough.noise_range) == (0.005, 0.05), rough.noise_range
        rough.noise_range = _ROUGH_NOISE
        rough.scale_with_difficulty = True

    if play:
        return cfg

    # ================= G: relative severity / cap gate =================
    rl = cfg.curriculum["robust_lanes"]
    assert "ref_lane" not in rl.params, rl.params
    rl.params = {**rl.params, **_REF}

    # ================= P: payload lane at the 10 kg cap =================
    pl = cfg.events["lane_payload"]
    assert tuple(pl.params["mass_range_hard"]) == (0.0, 15.0), pl.params
    pl.params = {**pl.params, "mass_range_hard": _PAYLOAD_MASS_HARD, "corner_frac_hard": _CORNER_HARD}
    return cfg
