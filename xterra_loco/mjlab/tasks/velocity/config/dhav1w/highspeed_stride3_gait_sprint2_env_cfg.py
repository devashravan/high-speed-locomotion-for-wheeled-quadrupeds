"""dhav1w ``highspeed_stride3_gait_sprint2`` env: ``highspeed_stride3_gait_sprint``
made precise, launch-safe and robust, keeping its speed.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint2-Dhav1w-Phase3``
(``highspeed_stride3_gait_sprint2_rl_cfg.py``). Same actor / critic observations,
actions, network and deploy contract as gait_sprint: gait_sprint ``model_700``
warm-starts as is. Builds on
:func:`.highspeed_stride3_gait_sprint_env_cfg.dhav1w_highspeed_stride3_gait_sprint_env_cfg`.
Plan: project doc ``claude/sprint2-plan.md``; results that motivate it: CHANGES.md §10.

gait_sprint model_700 (proxy 5.79 m/s, 100 m 18.7 s, 23/23, stall guard PASS)
still: overshoots every command by 5-18 %; drifts up to 0.96 m on 10 cm bumps;
rolls 38-53 deg and is thrown 4-9 m off line on 10 cm blocks at 5.5 m/s;
saturates leg torque 0.39 of the time; and later checkpoints of the same run
(1200-2400) grew a stall band (2.0-3.5 m/s from standstill, up to 10 failing
scenarios, some rolling backwards) as the CaT constraints tightened, the same
pattern as the failed gait_eval run (CHANGES §9).

A. PRECISION
A1. ``directional_progress`` ``cmd_cap_factor`` 1.05 -> 1.0: progress past the
    command no longer pays.
A2. ``overspeed`` (-2.0): ``clamp(v_x - 1.02 cmd_x, 0, 1)^2`` on commands
    >= 0.5 m/s.
A3. ``lateral_slip`` (-0.5 x g): ``(v_y - cmd_y)^2``, speed-gated (3.0 -> 3.5).
A4. Lower exploration (rl cfg): std cap 0.5 -> 0.35, entropy 0.003 -> 0.001.
    (The exam already only lowers the cap above rel err 0.40; no change there.)
B. LAUNCH, NO STALL
B1. No CaT: the ``cat`` observation group is dropped and the rl cfg is the stock
    velocity-estimator PPO. The calf stop is left to ``calf_end_stop`` (-30).
B2. Step-start lane 15 % -> 25 % of starts; 60 % of them U(2.0, 3.5) m/s (the
    stall band), 40 % U(3.5, 6.0) (full launches); 30 % also turning.
C. ROBUSTNESS
C1. Motor strength x U(0.9, 1.1) per joint per episode, legs and wheels
    (``motor_strength_scale``).
C2. Ground per episode (``wheel_contact_softness``): rolling friction
    U(0.005, 0.015) m around the evaluator's 0.01, contact time constant
    U(0.02, 0.03) s (grass / turf).
C3. Dashes and step starts on the ``obstacles`` column too (2-10 cm discrete
    blocks, by terrain level), dash range there U(3.5, 5.5) m/s.

Unchanged: evaluator contact, Sprint reweighting (gate 3.0 -> 3.5, touchdown
prices, ``sprint_speed``, ``wheel_brake``), mirror actor, every other reward,
pushes, payload / COM, friction range, terrain mix, speed curriculum.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraSprintVelocityCommandCfg

from .highspeed_stride3_gait_sprint_env_cfg import (
    CAT_GROUP,
    _SPRINT_V0,
    _SPRINT_V1,
    dhav1w_highspeed_stride3_gait_sprint_env_cfg,
)
from .new_env_cfg import _LEGS

# A
_PROGRESS_CAP_FACTOR = 1.0
_OVERSPEED_WEIGHT = -2.0
_OVERSPEED_RATIO = 1.02
_LATERAL_SLIP_WEIGHT = -0.5
# B
_REL_STEP_ENVS = 0.25
_STEP_RANGE = (2.0, 3.5)
_STEP_RANGE_HI = (3.5, 6.0)
_STEP_HI_FRAC = 0.4
# C
_MOTOR_SCALE_RANGE = (0.9, 1.1)
_ROLLING_RANGE = (0.005, 0.015)    # [m]
_TIMECONST_RANGE = (0.02, 0.03)    # [s]
_OBSTACLE_DASH_RANGE = (3.5, 5.5)  # [m/s]
_OBSTACLE_COLUMN = "obstacles"

_WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in _LEGS)


def dhav1w_highspeed_stride3_gait_sprint2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """gait_sprint + command precision, no CaT, wider step-start lane, motor and
    ground randomisation, 10 cm block dashes."""
    cfg = dhav1w_highspeed_stride3_gait_sprint_env_cfg(play=play)
    R = cfg.rewards

    # ================= B1: no CaT =================
    assert CAT_GROUP in cfg.observations, list(cfg.observations)
    cfg.observations.pop(CAT_GROUP)

    # ================= A1: progress capped at the command =================
    prog = R["directional_progress"]
    assert prog.params.get("cmd_cap_factor") == 1.05, prog.params.get("cmd_cap_factor")
    prog.params = {**prog.params, "cmd_cap_factor": _PROGRESS_CAP_FACTOR}

    # ================= A2: overspeed =================
    R["overspeed"] = RewardTermCfg(
        func=xr.overspeed, weight=_OVERSPEED_WEIGHT,
        params={"command_name": "twist", "ratio": _OVERSPEED_RATIO, "cmd_min": 0.5},
    )

    # ================= A3: sideways slip while running =================
    inner = xr.lateral_velocity_error_l2
    R["lateral_slip"] = RewardTermCfg(
        func=xr.speed_gated, weight=_LATERAL_SLIP_WEIGHT,
        params={"_inner": f"{inner.__module__}.{inner.__qualname__}", "_cmd": "twist",
                "_v0": _SPRINT_V0, "_v1": _SPRINT_V1, "command_name": "twist"},
    )

    if play:
        return cfg

    # ================= B2: wider step-start lane =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraSprintVelocityCommandCfg), type(twist)
    twist.rel_step_envs = _REL_STEP_ENVS
    twist.step_range = _STEP_RANGE
    twist.step_range_hi = _STEP_RANGE_HI
    twist.step_hi_frac = _STEP_HI_FRAC

    # ================= C3: dashes over 10 cm blocks =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    assert gen is not None and _OBSTACLE_COLUMN in gen.sub_terrains, "no obstacles column"
    if _OBSTACLE_COLUMN not in twist.dash_terrains:
        twist.dash_terrains = (*twist.dash_terrains, _OBSTACLE_COLUMN)
    twist.dash_terrain_ranges = {**dict(twist.dash_terrain_ranges or {}),
                                 _OBSTACLE_COLUMN: _OBSTACLE_DASH_RANGE}
    caps = dict(twist.terrain_speed_caps or {})
    assert caps.get(_OBSTACLE_COLUMN, float("inf")) >= _OBSTACLE_DASH_RANGE[1], caps

    # ================= C1, C2: motor and ground randomisation =================
    cfg.events["motor_strength"] = EventTermCfg(
        func=xdr.motor_strength_scale, mode="reset",
        params={"scale_range": _MOTOR_SCALE_RANGE, "asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.events["wheel_contact_softness"] = EventTermCfg(
        func=xdr.wheel_contact_softness, mode="reset",
        params={"timeconst_range": _TIMECONST_RANGE, "rolling_range": _ROLLING_RANGE,
                "asset_cfg": SceneEntityCfg("robot", geom_names=_WHEEL_GEOMS)},
    )

    return cfg
