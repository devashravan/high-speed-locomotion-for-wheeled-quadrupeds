"""dhav1w ``highspeed_stride3_gait_sprint`` env: the gait-mirror task on the
evaluator's wheels, with Soumil's Sprint re-weighting for speed and two guards
that keep the stability the gait-mirror policy already has.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint-Dhav1w-Phase3``
(mirror-equivariant actor, CaT PPO; ``highspeed_stride3_gait_sprint_rl_cfg.py``).
Same actor / critic observations, actions, network and deploy contract as the
gait-mirror task: gait mirror ``model_1999`` warm-starts as is (the ``cat``
group feeds neither network). Builds on
:func:`.highspeed_stride3_gait_env_cfg.dhav1w_highspeed_stride3_gait_env_cfg`.

Evidence:
* Soumil's Sprint (``tg-teacher-wip`` 274c757) took model_9799 from 4.65 to
  5.12 m/s steady (100 m 22.50 -> 20.60 s) on the evaluator's wheels: the
  touch-priced penalties had summed -0.78 against +0.27 for the speed rewards.
* Our ``highspeed_stride3_gait_eval`` (CHANGES §9) showed evaluator contact
  alone gains speed (4.68 -> 4.79 over its run) but CaT with the motor-region
  and calf-speed constraints at p_max 0.05 produced a stall band (2.0-3.5 m/s
  commands from standstill: robot stays put). CaT on the calf stop did fix
  the calf margin (-0.053 -> +0.084 rad).

SPEED
E1. Evaluator contact ``EVAL_COLLISION`` (wheels condim 6, friction
    0.8 / 0.02 / 0.01, solimp width 0.001; body condim 3; self-collision on),
    also in play mode.
P1. Speed gate 3.2 -> 4.2 becomes 3.0 -> 3.5 m/s on every gated reward term
    (``_v0/_v1``, ``v0/v1``, ``speed_v0/speed_v1``): a 3.5 m/s command was 70 %
    priced like rolling.
P2. Touchdown prices capped and faded: ``soft_landing`` max_force 300 N, fade
    0.5 -> 0.8; ``ground_reaction_force_moving`` reference 100 -> 250 N (100 N
    saturates once fewer than 2.25 wheels carry the 225 N).
P3. ``sprint_speed`` (+2.0): linear pay per m/s above 3.0 m/s on >= 3.5 m/s
    commands, capped at the command (Soumil's term + the cap).
P4. ``wheel_brake`` (-1e-3): |F| x forward skid of grounded wheels, gated.
P5. Speed exam above 3.4 m/s: fall bars 10/20 % -> 15/25 %; start cap 4.6.

STABILITY (kept from the gait-mirror task, plus two guards)
G1. Step-start lane (``XTerraSprintVelocityCommand``): 15 % of episode starts
    on flat / random_rough begin at rest with a step command U(1.5, 4.5) m/s
    and NO ramp (30 % also turning): the proxy's sweep / yaw start, where the
    eval run stalled.
G2. CaT on calf extension stop (0.02 rad), hip tuck (0.25 rad) and tilt (35 deg)
    ONLY, p_max 0.02. No motor-region or calf-speed constraint.

Not changed: mirror actor, swing clearance, stroke and trot terms, all hardware
penalties, pushes, payload / COM, friction range, terrain mix, yaw envelope,
tracking kernels (the failed run's sharp kernel and wider yaw envelope are NOT
used).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import dataclasses

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import EVAL_COLLISION
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    XTerraSprintVelocityCommandCfg,
    XTerraStrideVelocityCommandCfg,
)

from .env_cfgs import AXLE_SITES
from .highspeed_run_env_cfg import _SPEED_V0, _SPEED_V1
from .highspeed_stride3_gait_env_cfg import dhav1w_highspeed_stride3_gait_env_cfg
from .new_env_cfg import _LEGS

CAT_GROUP = "cat"
# P1
_SPRINT_V0 = 3.0
_SPRINT_V1 = 3.5
_GATE_KEYS = (("_v0", "_v1"), ("v0", "v1"), ("speed_v0", "speed_v1"))
# P2
_LANDING_MAX_FORCE = 300.0
_LANDING_FADE = 0.8
_GRF_REFERENCE = 250.0
# P3, P4
_SPRINT_SPEED_WEIGHT = 2.0
_WHEEL_BRAKE_WEIGHT = -1.0e-3
# P5
_FALL_UP_ABOVE = 0.15
_FALL_DOWN_ABOVE = 0.25
_X_START = 4.6
# G1
_REL_STEP_ENVS = 0.15
_STEP_RANGE = (1.5, 4.5)
_STEP_YAW_FRAC = 0.3
# G2
_CAT_P_MAX = 0.02
_CAT_CALF_STOP_MARGIN = 0.02
_CAT_HIP_TUCK_LIMIT = 0.25
_CAT_TILT_DEG = 35.0

_WHEEL_JOINTS = tuple(f"{leg}_wheel_joint" for leg in _LEGS)


def _sprint_gate(R: dict) -> int:
    """Move every stride-gate (3.2 -> 4.2) to the sprint gate; returns the count."""
    n = 0
    for t in R.values():
        for lo, hi in _GATE_KEYS:
            if t.params.get(lo) == _SPEED_V0 and t.params.get(hi) == _SPEED_V1:
                t.params = {**t.params, lo: _SPRINT_V0, hi: _SPRINT_V1}
                n += 1
    return n


def dhav1w_highspeed_stride3_gait_sprint_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Gait-mirror env + evaluator contact + Sprint re-weighting + step-start lane
    + calf / hip / tilt CaT."""
    cfg = dhav1w_highspeed_stride3_gait_env_cfg(play=play)
    R = cfg.rewards

    # ================= E1: evaluator contact =================
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=(EVAL_COLLISION,))

    # ================= P1: sprint gate =================
    assert _sprint_gate(R) >= 10, "the stride gate was not found on the reward terms"

    # ================= P2: touchdown prices =================
    sl = R["soft_landing"]
    assert sl.func is xr.speed_relaxed and "_relax" in sl.params, sl.params
    sl.params = {**sl.params, "max_force": _LANDING_MAX_FORCE, "_relax": _LANDING_FADE}
    grf = R["ground_reaction_force_moving"]
    assert "reference_force" in grf.params, grf.params
    grf.params = {**grf.params, "reference_force": _GRF_REFERENCE}
    for name in ("action_rate", "smoothness"):
        assert R[name].params.get("_relax") == 0.8, (name, R[name].params.get("_relax"))

    # ================= P3: linear speed pay =================
    R["sprint_speed"] = RewardTermCfg(
        func=xr.sprint_speed, weight=_SPRINT_SPEED_WEIGHT,
        params={"command_name": "twist", "cmd_min": _SPRINT_V1, "v_floor": _SPRINT_V0,
                "v_ceiling": 6.0, "cap_at_command": True},
    )

    # ================= P4: skidding wheels =================
    R["wheel_brake"] = RewardTermCfg(
        func=xr.wheel_brake, weight=_WHEEL_BRAKE_WEIGHT,
        params={"sensor_name": "wheels_ground_contact",
                "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
                "wheel_cfg": SceneEntityCfg("robot", joint_names=_WHEEL_JOINTS, preserve_order=True),
                "command_name": "twist", "v0": _SPRINT_V0, "v1": _SPRINT_V1, "max_slip": 2.0},
    )

    # ================= G2: CaT, calf / hip / tilt only =================
    cfg.observations[CAT_GROUP] = ObservationGroupCfg(
        terms={"cat_delta": ObservationTermCfg(
            func=xo.cat_constraint_delta,
            params={"p_max": _CAT_P_MAX, "calf_stop_margin": _CAT_CALF_STOP_MARGIN,
                    "hip_tuck_limit": _CAT_HIP_TUCK_LIMIT, "tilt_deg": _CAT_TILT_DEG,
                    "use_mor": False, "use_calf_speed": False},
        )},
        concatenate_terms=True,
        enable_corruption=False,
    )

    # ================= G1: step-start lane (command class) =================
    old = cfg.commands["twist"]
    assert type(old) is XTerraStrideVelocityCommandCfg, type(old)
    twist = XTerraSprintVelocityCommandCfg(**{k: getattr(old, k) for k in old.__dataclass_fields__})
    cfg.commands["twist"] = twist

    if play:
        return cfg

    twist.rel_step_envs = _REL_STEP_ENVS
    twist.step_range = _STEP_RANGE
    twist.step_yaw_frac = _STEP_YAW_FRAC

    # ================= P5: speed exam =================
    speed = cfg.curriculum["speed_levels"]
    for k in ("x_start", "max_fall_frac_up_above", "min_fall_frac_down_above"):
        assert k in speed.params, (k, speed.params)
    speed.params = {**speed.params, "x_start": _X_START,
                    "max_fall_frac_up_above": _FALL_UP_ABOVE,
                    "min_fall_frac_down_above": _FALL_DOWN_ABOVE}

    return cfg
