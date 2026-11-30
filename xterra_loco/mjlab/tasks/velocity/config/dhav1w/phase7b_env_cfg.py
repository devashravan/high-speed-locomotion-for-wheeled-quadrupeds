"""dhav1w ``phase7b`` env: Phase7 + gait clock / bound prior, narrow CaT, heading, leg-speed exam.

Phase7 ``model_3000`` was stable but locked its legs (action change rate 0.01
vs P5's 0.27), topped out at ~3.1 m/s at any full-stick speed, and drifted
45 m / 63 deg over a 100 m dash. Changes (``docs/phase7b.md``):

1. Gait prior (``mdp/phase7b.py``): per-env clock, ``gait_phase`` obs group
   ([sin, cos]) read by the policy, ``bound_gait_clock`` reward (weight
   ``XT7B_GAIT_W``, 1.0) above 3.2 m/s target speed. ``beyond_roll_speed_linear`` 1.5 -> 2.5.
4. Narrow CaT: tilt and tumbling rate only (leg-link contact and torque rules
   removed); delta halved at 5 m/s.
5. Heading: heading-controlled share 0.30 -> 0.45, per-env gain 0.8-2.5 (was a
   fixed 0.5), heading-target jumps of +-0.6 rad every 2-5 s;
   ``yaw_integral_tracking`` (+0.75); ``heading_hold`` -0.5 -> -1.0.
7. Speed exam above the rolling limit judges falls and distance-average speed,
   not tight tracking: promote at rel err < 30 % (was 15 %), abs bar 0.8 m/s +
   0.15 per m/s above 3.4; fall bars unchanged (raise < 5 %, lower > 12 %).
   Full-stick lane 30 % -> 15 %, never on the flat column.
Also: ``joint_pos_penalty``'s inner reward read the observed command; now the target.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase7b as p7b

from .phase7_env_cfg import EXAM_7, TARGET, dhav1w_phase7_env_cfg

EXAM_7B = {**EXAM_7,
           "hi_promote_err": 0.30, "abs_up_at_roll": 0.80, "abs_up_slope": 0.15,
           "hi_demote_err": 0.45, "abs_down_margin": 0.60}


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def dhav1w_phase7b_env_cfg(play: bool = False, stage: int | None = None,
                           history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase7_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards

    # ---- commands: gait clock, heading training, full-stick off flat ----
    old = cfg.commands["twist"]
    p7b.upgrade_to_phase7b_command(
        cfg,
        rel_fullstick_envs=0.0 if play else _f("XT7B_FULLSTICK", 0.15),
        rel_heading_envs=old.rel_heading_envs if play else 0.45,
        heading_gain_range=(0.8, 2.5),
        heading_jump=0.0 if play else 0.6,
    )
    cfg.observations["gait_phase"] = ObservationGroupCfg(
        terms={"gait_phase": ObservationTermCfg(func=p7b.gait_phase_obs, params={"command_name": "twist"})},
        concatenate_terms=True, enable_corruption=False)

    # ---- 1. bound prior + stronger pay above the rolling limit ----
    R["bound_gait_clock"] = RewardTermCfg(
        func=p7b.bound_gait_clock, weight=_f("XT7B_GAIT_W", 1.0),
        params={"target_command": TARGET, "clock_command": "twist", "swing": 0.35,
                "v_on": 3.2, "v_full": 4.2})
    if "beyond_roll_speed_linear" in R:
        R["beyond_roll_speed_linear"].weight = 2.5

    # ---- 4. narrow CaT ----
    cat = R["cat_constraints"]
    cat.params = {**cat.params, "p_leg": 0.0, "p_torque": 0.0, "torque_asset_cfg": None,
                  "speed_command": TARGET, "speed_v_on": 3.5, "speed_v_full": 5.0, "speed_scale": 0.5}

    # ---- 5. heading ----
    R["yaw_integral_tracking"] = RewardTermCfg(
        func=p7b.yaw_integral_tracking, weight=0.75,
        params={"command_name": TARGET, "tau_s": 2.0, "std": 0.1})
    if "heading_hold" in R:
        R["heading_hold"].weight = -1.0

    # nested command names (speed_relaxed wrappers) also read the target
    for term in R.values():
        ip = (term.params or {}).get("inner_params")
        if isinstance(ip, dict) and ip.get("command_name") == "twist":
            term.params = {**term.params, "inner_params": {**ip, "command_name": TARGET}}

    if play:
        return cfg

    # ---- 7. speed exam above the rolling limit ----
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "exam_kwargs": dict(EXAM_7B)}
    return cfg
