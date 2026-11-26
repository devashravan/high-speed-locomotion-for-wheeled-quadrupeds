"""...Tile40PrivLat12AbsCapsClearDrive: Clear with the DRIVE posture terms (stage M.27, MOE_IMPLEMENTATION_REPORT.md):
the thigh sweeps the stride, the knee stays in a moderately extended band in stance at speed, and the stance wheel pushes. Resumes Clear
``model_6800`` (queue name ``only_drive``); ``csw_drive`` is the same on top of every M.25 change.

The mechanism (each piece from a measurement on this robot or a published result):

* All horizontal force reaches the ground through the wheel contact: force = (wheel motor torque - the wheel's own
  damping and friction) / 0.086 m. Near its top speed a wheel has no torque left (~8 N at 38 rad/s, ~40 N at 30,
  ~80 N at 20), so the legs are the gearbox: sweeping the axle back in stance lowers the wheel's ground speed, the
  wheel keeps torque and pushes. Body speed = wheel rim speed + the legs' stance sweep (phase2_split_vpies_progress.md;
  wheeled-legged driving and stepping as one motion, Bjelonic et al., RA-L 2019 and 2020).
* The sweep should come from the thigh: it has the longest lever (0.33-0.37 m of axle per rad) and unused headroom
  (~0.31 of its speed range, 55-70 % of its torque at p99), while the knee runs at ~0.70 of its zero-torque speed
  (REPORT_stage_analysis.md 7.4). Spreading the work over the motors so none sits on its torque-speed limit is the
  approach of Shin et al. 2023 (HOUND, 6.5 m/s). A6 (5.34 -> 5.72 m/s) and the 7.8 m/s policy both drive the stride
  with the thigh.
* A crouched knee shortens the thigh's lever (0.330 m/rad at -1.59 rad vs 0.366 at -1.36) and lowers the body, but
  the knee is not held stiff: its late-stance extension also sweeps the axle back and lifts the body, and its flexion
  absorbs touchdown. Only the stance posture at speed on the flat and rough columns is charged (Park et al. 2017:
  speed comes from the stance impulse and its timing, not a fixed leg shape).

Terms (weights strong on purpose: each is worth up to ~1-2 per second against ~4 per second of speed reward, so the
gait moves; all three ramp in from 0 over ``RAMP_ITERS`` updates on the resume):

* ``stance_knee_band`` (``KNEE_WEIGHT`` -6, :func:`.rewards.stance_knee_band`): stance knee outside
  ``KNEE_BAND`` [-1.45, -1.15] rad, ((distance outside) / 0.15)^2: 1 at -1.60 (model_4400's crouch) and at -1.00;
  commanded 4 -> 5 m/s, on flat and random_rough only. Too bent shortens the thigh's lever; too straight costs the
  stance leg its spring and its push: from -1.36 to -0.95 the thigh's lever grows only 0.363 -> 0.397 m/rad while the
  knee's stroke falls 0.123 -> 0.040 m/rad (dhav1w.xml), so landings go stiff and the gait erratic. clear_6800's
  stance knees average -1.36 / -1.37 front, -1.42 / -1.49 rear (8.4): inside the band but for the rear right.
* ``stance_thigh_sweep`` (``THIGH_WEIGHT`` +2, :func:`.rewards.stance_thigh_sweep`): the backward axle speed the
  thigh alone makes in stance, up to 3 m/s, commanded 3.5 -> 4.5 m/s. ``stance_retraction`` keeps paying the net.
* ``stance_wheel_drive`` (``WHEEL_DRIVE_WEIGHT`` +2, :func:`.rewards.stance_wheel_drive`): net drive torque of the
  stance wheels rolling forward with grip, up to 3 N.m (~35 N), commanded 3.5 -> 4.5 m/s. The counterpart of the
  base's ``wheel_idle_spin``; the asked target stays under the base's wheel limits where those are applied.
* ``leg_load_balance`` (``BALANCE_WEIGHT`` -2, :func:`.rewards.leg_load_balance`): the four hips, four thighs, four
  knees and four wheels should each share their load: per type, the spread (coefficient of variation) of each
  motor's RMS torque use over ~0.5 s (2-3 strides) beyond a 0.2 dead zone, while moving. Torque squared is a motor's
  heat; HOUND spreads torque over the legs so no motor is the bottleneck. Ours: rear thighs 6 W of positive work vs
  24 W front on the dash (7.3), two hips pinned at 40 N.m under a corner payload while the others averaged ~9 (12.1).
  Averaged over strides so the trot's alternation is free; the dead zone leaves the COM's front / rear share.

Knee speed limit (sweep of 2026-11-26, M.27): ``calf_over_no_load`` (knee past its 12.15 rad/s no-load speed, the
judge's knee limit) goes -15 -> ``CALF_OVERSPEED_WEIGHT`` -45. In the sweep csw_both had 22-26 runs with a knee past
12.15 rad/s against clear_6800's 8, all on obstacles and stacked cases (bars, blocks, uneven dashes: landing and
stepping impacts that back-drive the knee), while the term itself only doubled in training (-0.15 -> -0.37): the
weight was too weak against the stride terms. The threshold stays at the motor's real limit (Shin et al. 2023: keep
each motor inside its operating region); a soft limit below it (85 %, LegClearRobustCalf) slowed the stride before.
The torque soft limit is unchanged. The network is unchanged, so model_6800 resumes strictly.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)

LEGS = ("FL", "FR", "RL", "RR")  # contact-sensor order
KNEE_BAND, KNEE_SCALE = (-1.45, -1.15), 0.15  # [rad]
KNEE_TERRAINS = ("flat", "random_rough")
KNEE_WEIGHT = -6.0
THIGH_MAX_RATE = 3.0  # [m/s]
THIGH_WEIGHT = 2.0
WHEEL_DRIVE_REF = 3.0  # [N.m]
WHEEL_DRIVE_WEIGHT = 2.0
BALANCE_WEIGHT = -2.0
CALF_OVERSPEED_WEIGHT = -45.0  # was -15
BALANCE_DEAD_ZONE = 0.2
DRIVE_TERMS = ("stance_knee_band", "stance_thigh_sweep", "stance_wheel_drive", "leg_load_balance")
RAMP_ITERS, STEPS_PER_ITER = 300, 24


def _sel(kind: str, names: tuple[str, ...]) -> SceneEntityCfg:
    return SceneEntityCfg("robot", preserve_order=True, **{kind: names})


def apply_drive(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """The four drive terms, ramped in (on an env that already ramps the wheel terms, they join that ramp)."""
    R = cfg.rewards
    assert not set(DRIVE_TERMS) & set(R)
    sensor = {"sensor_name": "wheels_ground_contact", "command_name": "twist"}
    R["stance_knee_band"] = RewardTermCfg(
        func=xr.stance_knee_band, weight=KNEE_WEIGHT,
        params={**sensor, "asset_cfg": _sel("joint_names", tuple(f"{l}_calf_joint" for l in LEGS)),
                "q_lower": KNEE_BAND[0], "q_upper": KNEE_BAND[1], "scale": KNEE_SCALE, "terrains": KNEE_TERRAINS},
    )
    R["stance_thigh_sweep"] = RewardTermCfg(
        func=xr.stance_thigh_sweep, weight=THIGH_WEIGHT,
        params={**sensor, "thigh_body_cfg": _sel("body_names", tuple(f"{l}_thigh_link" for l in LEGS)),
                "thigh_joint_cfg": _sel("joint_names", tuple(f"{l}_thigh_joint" for l in LEGS)),
                "site_cfg": _sel("site_names", tuple(f"{l}_axle" for l in LEGS)), "max_rate": THIGH_MAX_RATE},
    )
    R["stance_wheel_drive"] = RewardTermCfg(
        func=xr.stance_wheel_drive, weight=WHEEL_DRIVE_WEIGHT,
        params={**sensor, "wheel_cfg": _sel("joint_names", tuple(f"{l}_wheel_joint" for l in LEGS)),
                "site_cfg": _sel("site_names", tuple(f"{l}_axle" for l in LEGS)),
                "body_cfg": _sel("body_names", tuple(f"{l}_wheel" for l in LEGS)), "drive_ref": WHEEL_DRIVE_REF},
    )
    R["leg_load_balance"] = RewardTermCfg(
        func=xr.leg_load_balance, weight=BALANCE_WEIGHT,
        params={"command_name": "twist", "dead_zone": BALANCE_DEAD_ZONE,
                "asset_cfg": _sel("joint_names", tuple(f"{l}_{j}_joint" for j in ("hip", "thigh", "calf", "wheel")
                                                       for l in LEGS))},
    )
    assert R["calf_over_no_load"].weight == -15.0, R["calf_over_no_load"].weight
    R["calf_over_no_load"].weight = CALF_OVERSPEED_WEIGHT
    if play:
        return cfg
    C = cfg.curriculum
    if "wheel_headroom_ramp" in C:  # one ramp per env (reward_weight_ramp keeps one state)
        t = C["wheel_headroom_ramp"]
        t.params = {**t.params, "terms": (*t.params["terms"], *DRIVE_TERMS)}
    else:
        C["drive_ramp"] = CurriculumTermCfg(
            func=xc.reward_weight_ramp, params={"terms": DRIVE_TERMS, "ramp_steps": RAMP_ITERS * STEPS_PER_ITER},
        )
    if "stack_levels" in C:  # keep the stack curriculum last
        C["stack_levels"] = C.pop("stack_levels")
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_drive_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_drive(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(play=play), play)
