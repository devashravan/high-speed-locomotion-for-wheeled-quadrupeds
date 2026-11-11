"""dhav1w ``highspeed_stride3_gait_sprint6`` env: sprint5's speed (6.5+ m/s) with
the hardware safety it lost and one clean, controllable gait from 4 to 7 m/s.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint6-Dhav1w-Phase3``
(variant A) and ``...GaitSprint6NoStance...`` (variant B: A without G2), both
with ``highspeed_stride3_gait_sprint6_rl_cfg.py`` (CaT PPO). Same actor / critic
observations, actions, network and deploy contract as gait_sprint5: sprint5
``model_1900`` (or sprint4 ``model_300``, variant C) warm-starts as is (the
``cat`` group feeds neither network). Builds on
:func:`.highspeed_stride3_gait_sprint5_env_cfg.dhav1w_highspeed_stride3_gait_sprint5_env_cfg`.
Plan and measurements: project doc ``claude/sprint6-plan.md``. Train with
``--max_delay 6``.

Eval v3 on sprint5 model_1900 (``--vmax 7.0``): top 6.68 m/s, 100 m 16.5 s, no
falls, stand posture fixed; but gate 52/54 (same-side wheel self-contact,
dash wheel gap 1.9-3.0 cm), rear calves past the real stop 27-53 % of the
4-7 m/s rungs, every rung 4-7 WARN: one gait template from 4 to 7 m/s
(31-38 ms stance, ~190 ms air, 52 % flight), diagonal correlation 0.64 -> 0.15
(gallop from 5.5), roll sd 1.1 -> 2.0 deg, leg saturation 0.11 -> 0.56,
overspeed +8 % at 4.5-5.0.

H. HARDWARE SAFETY
H1. Real calf stop (-0.86 rad) back in training: sprint5's training-only stop
    (-0.94) taught the policy to rest the calf on it with a target further
    out (docs/doc.md §27.3). ``calf_end_stop`` margin 0.02 -> 0.05 rad (from
    the real stop now).
H2. CaT (``cat`` group, p_max 0.02) on calf stop (0.02 rad), hip tuck (0.25 rad)
    and tilt (35 deg) only, calf margin 0.02: gait_sprint's config, which took the joint margin
    from -0.053 to -0.007 rad without a stall (CHANGES §10).
H3. New ``calf_target_excess`` (-2): calf PD targets past -0.90 rad, capped
    at 0.25 rad per joint (model_300 at 6 m/s: ~0.9 rad summed, -1.8 / s).
H4. Wheel gap in CaT: centre distance predicted 30 ms ahead inside 2r + 3 cm;
    linear ``wheel_clearance`` -30 -> -60.
G. CLEAN GAIT 4-7 m/s
G1. New ``diag_pair_state`` (+1.2, HOUND's gait reward) and
    ``diag_contact_mismatch`` (-0.3); ``trot_gait`` 2.5 -> 1.0.
G2. New ``stance_duration`` (-0.05 per stride): stance vs a target that shrinks
    with speed (120 ms at 4 m/s, 90 at 5, 60 at 6, 45 at 7).
G3. New ``base_motion_run`` (-1.5 x (0.8 v_z^2 + 0.2 (|w_x| + |w_y|)), HOUND's
    form) replaces ``body_vz_run`` and ``body_rollpitch_run``.
G4. Cruise lane (``XTerraSprint6VelocityCommand``): 25 % of the dash episodes
    hold a straight command in 4-7 m/s, first drawn from the worst-ridden
    0.5 m/s bins, then moved within +-1 m/s of the body speed.
G5. ``overspeed`` -2 -> -8.
G6. New ``touchdown_vz`` (-0.02 per landing, HOUND's contact velocity).
Y. ``track_yaw_run`` +1 -> +2.

Live check on gait_sprint4 model_300 at a 6 m/s command (5.56 m/s), new terms at
full weight: stance -0.58 / s, base motion -0.48, touchdown -0.58, calf target
-0.74, mismatch -0.12, diagonal state +0.27 (sum ~ -2.2 / s, about the sprint
pay); CaT delta 0.011 per step.

Schedule: the new terms ramp in over iterations 0-300; sprint5's terms are on
at full weight from iteration 0 (the donor was trained with them).
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import get_spec
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    XTerraSprint5VelocityCommandCfg,
    XTerraSprint6VelocityCommandCfg,
)

from .highspeed_stride3_gait_sprint4_env_cfg import _STEPS_PER_IT, _dotted
from .highspeed_stride3_gait_sprint5_env_cfg import (
    _CALF_JOINTS,
    _WHEEL_BODIES,
    dhav1w_highspeed_stride3_gait_sprint5_env_cfg,
    get_spec_training_calf_margin,
)

CAT_GROUP = "cat"
# H
_CALF_END_STOP_MARGIN = 0.05            # [rad] from the real -0.86 stop
_CAT_P_MAX = 0.02
_CAT_CALF_STOP_MARGIN = 0.02            # [rad] gait_sprint's value
_CAT_HIP_TUCK_LIMIT = 0.25              # [rad]
_CAT_TILT_DEG = 35.0
_CAT_WHEEL_GAP_MARGIN = 0.03            # [m] rim to rim
_CAT_WHEEL_GAP_LOOKAHEAD = 0.03         # [s] the --max_delay 6 latency
_CALF_TARGET_LIMIT = -0.90              # [rad]
_CALF_TARGET_WEIGHT = -2.0
_CALF_TARGET_MAX = 0.25                 # [rad] per joint
_WHEEL_CLEARANCE_WEIGHT = -60.0
# G
_SPEED_GATE = 3.5, 4.0                  # [m/s] commanded
_TROT_WEIGHT = 1.0
_DIAG_STATE_WEIGHT = 1.2
_DIAG_MISMATCH_WEIGHT = -0.3
_STANCE_WEIGHT = -0.05
_STANCE_SWEEP = 0.18                    # [m] affordable stance stroke
_STANCE_V_ROLL = 3.0                    # [m/s] stance wheel rolling speed
_STANCE_T = (0.045, 0.12)               # [s] target clip
_BASE_MOTION_WEIGHT = -1.5
_OVERSPEED_WEIGHT = -8.0
_TOUCHDOWN_VZ_WEIGHT = -0.02
_REL_CRUISE_DASH = 0.25
_CRUISE_RANGE = (4.0, 7.0)
# Y
_YAW_RUN_WEIGHT = 2.0
# schedule
_RAMP = 300 * _STEPS_PER_IT             # env steps
_ADAPT_PERIOD = 50 * _STEPS_PER_IT


def _ramped(key: str, inner, **params) -> dict:
    """Params of an ``adaptive_scaled`` term: ``inner(**params)`` x the phase ramp."""
    return {"_ainner": _dotted(inner), "_akey": key, **params}


def dhav1w_highspeed_stride3_gait_sprint6_env_cfg(play: bool = False, stance: bool = True) -> ManagerBasedRlEnvCfg:
    """gait_sprint5 + H (real calf stop, CaT on calf / hip / tilt / wheel gap,
    calf target) + G (HOUND gait reward, diagonal mismatch, speed-scheduled
    stance, base motion, cruise lane, overspeed, soft touchdown) + Y.
    ``stance=False`` is variant B (no G2)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint5_env_cfg(play=play)
    R = cfg.rewards
    new_keys: list[str] = []

    def add(name: str, weight: float, params: dict) -> None:
        assert name not in R, name
        R[name] = RewardTermCfg(func=xr.adaptive_scaled, weight=weight, params=params)
        new_keys.append(params["_akey"])

    gate = {"command_name": "twist", "v0": _SPEED_GATE[0], "v1": _SPEED_GATE[1]}
    contact = {"sensor_name": "wheels_ground_contact"}

    # ================= H1: real calf stop =================
    robot = cfg.scene.entities["robot"]
    assert robot.spec_fn is get_spec_training_calf_margin, robot.spec_fn
    cfg.scene.entities["robot"] = dataclasses.replace(robot, spec_fn=get_spec)
    calf = R["calf_end_stop"]
    assert calf.params["margin"] == 0.02, calf.params
    calf.params = {**calf.params, "margin": _CALF_END_STOP_MARGIN}

    # ================= H2 / H4: CaT on calf, hip tuck, tilt, wheel gap =================
    assert CAT_GROUP not in cfg.observations, list(cfg.observations)
    cfg.observations[CAT_GROUP] = ObservationGroupCfg(
        terms={"cat_delta": ObservationTermCfg(
            func=xo.cat_constraint_delta,
            params={"p_max": _CAT_P_MAX, "calf_stop_margin": _CAT_CALF_STOP_MARGIN,
                    "hip_tuck_limit": _CAT_HIP_TUCK_LIMIT, "tilt_deg": _CAT_TILT_DEG,
                    "use_mor": False, "use_calf_speed": False,
                    "use_wheel_gap": True, "wheel_radius": 0.086,
                    "wheel_gap_margin": _CAT_WHEEL_GAP_MARGIN,
                    "wheel_gap_lookahead": _CAT_WHEEL_GAP_LOOKAHEAD},
        )},
        concatenate_terms=True,
        enable_corruption=False,
    )
    wc = R["wheel_clearance"]
    assert wc.weight == -30.0, wc.weight
    wc.weight = _WHEEL_CLEARANCE_WEIGHT

    # ================= H3: calf PD target =================
    add("calf_target_excess", _CALF_TARGET_WEIGHT, _ramped(
        "calf_target_excess", xr.calf_target_excess, limit=_CALF_TARGET_LIMIT, max_excess=_CALF_TARGET_MAX,
        asset_cfg=SceneEntityCfg("robot", joint_names=_CALF_JOINTS, preserve_order=True)))

    # ================= G1: diagonal pairs (HOUND) =================
    trot = R["trot_gait"]
    assert trot.weight == 2.5, trot.weight
    trot.weight = _TROT_WEIGHT
    add("diag_pair_state", _DIAG_STATE_WEIGHT, _ramped("diag_pair_state", xr.diag_pair_state, **contact, **gate))
    add("diag_contact_mismatch", _DIAG_MISMATCH_WEIGHT, _ramped(
        "diag_contact_mismatch", xr.diag_contact_mismatch, **contact, **gate))

    # ================= G2: speed-scheduled stance =================
    if stance:
        add("stance_duration", _STANCE_WEIGHT, _ramped(
            "stance_duration", xr.stance_duration, **contact, **gate, sweep=_STANCE_SWEEP,
            v_roll=_STANCE_V_ROLL, t_min=_STANCE_T[0], t_max=_STANCE_T[1], min_air=0.04))

    # ================= G3: base motion at speed (HOUND) =================
    for name in ("body_vz_run", "body_rollpitch_run"):
        assert name in R, name
        R.pop(name)
    add("base_motion_run", _BASE_MOTION_WEIGHT, _ramped("base_motion_run", xr.base_motion_run, **gate))

    # ================= G5: overspeed =================
    ov = R["overspeed"]
    assert ov.weight == -2.0, ov.weight
    ov.weight = _OVERSPEED_WEIGHT

    # ================= G6: soft touchdown (HOUND contact velocity) =================
    add("touchdown_vz", _TOUCHDOWN_VZ_WEIGHT, _ramped(
        "touchdown_vz", xr.touchdown_vz, **contact, **gate,
        asset_cfg=SceneEntityCfg("robot", body_names=_WHEEL_BODIES, preserve_order=True)))

    # ================= Y: yaw at speed =================
    yaw = R["track_yaw_run"]
    assert yaw.weight == 1.0, yaw.weight
    yaw.weight = _YAW_RUN_WEIGHT

    if play:
        return cfg

    # ================= G4: cruise lane =================
    old = cfg.commands["twist"]
    assert type(old) is XTerraSprint5VelocityCommandCfg, type(old)
    cfg.commands["twist"] = XTerraSprint6VelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in dataclasses.fields(old)},
        rel_cruise_dash=_REL_CRUISE_DASH, cruise_range=_CRUISE_RANGE,
    )

    # ================= schedule: new terms ramp 0-300, sprint5's at full =================
    pb = cfg.curriculum["phase_b"]
    old_terms = pb.params["terms"]
    for gone in ("body_vz_run", "body_rollpitch_run"):
        old_terms.pop(gone)
    terms = {k: {**v, "always_on": True, "adaptive": False} for k, v in old_terms.items()}
    terms.update({k: {"adaptive": False} for k in new_keys})
    cfg.curriculum["phase_b"] = CurriculumTermCfg(
        func=xc.adaptive_penalty_weights,
        params={"terms": terms, "start_step": 0, "ramp_steps": _RAMP, "period_steps": _ADAPT_PERIOD,
                "eta": 0.0, "mult_max": 1.0},
    )

    cfg.events["touchdown_vz_reset"] = EventTermCfg(func=xr.touchdown_vz_reset, mode="reset")
    return cfg


def dhav1w_highspeed_stride3_gait_sprint6_nostance_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Variant B: sprint6 without the speed-scheduled stance target (G2)."""
    return dhav1w_highspeed_stride3_gait_sprint6_env_cfg(play=play, stance=False)
