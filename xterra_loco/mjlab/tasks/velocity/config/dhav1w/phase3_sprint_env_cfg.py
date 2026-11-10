"""dhav1w ``phase3_sprint`` env: the stage-5 speed stack re-weighted for the evaluator's wheels.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint``. Builds on
:func:`.phase3_eval_contact_env_cfg.dhav1w_phase3_eval_contact_env_cfg`. Obs, actions and the
actor are the Phase3 ones.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES
from .phase3_env_cfg import _speed_relax
from .phase3_eval_contact_env_cfg import dhav1w_phase3_eval_contact_env_cfg

_SPRINT_V0, _SPRINT_V1 = 3.0, 3.5   # the sprint lane starts at 3.5: full gate from its first command


def _sprint_rewards(R: dict) -> None:
    """analysis/reward_audit_stage5.md on the stage-5 speed stack, measured on the EvalContact
    fine-tune (steps 11000-11798): the four touch-priced penalties (soft_landing, GRF-moving,
    wheel_contact_cycles, wheel_air_dwell) summed -0.78 against +0.27 for the four speed rewards,
    wheel_air_time earned 0.003 (mean air time ~0.04 s) and the gate keyed at 3.2->4.2 left a 3.5
    command 70 % penalised. Physics (sim_gap_sweep): above 3.44 m/s a grounded wheel skids and
    brakes, so speed needs light, short contacts and flight."""
    # 1. Gate: full from the lane floor. Every term that carries the gate, whichever spelling.
    for t in R.values():
        for lo, hi in (("_v0", "_v1"), ("speed_v0", "speed_v1"), ("v0", "v1")):
            if lo in t.params:
                t.params = {**t.params, lo: _SPRINT_V0, hi: _SPRINT_V1}
    # 2. Touchdown prices: capped and faded at speed (300 N cap; fade 0.8 instead of stage 5's 0.5).
    R["soft_landing"].params = {**R["soft_landing"].params, "max_force": 300.0}
    _speed_relax(R, "soft_landing", 0.8)
    R["soft_landing"].params = {**R["soft_landing"].params, "_v0": _SPRINT_V0, "_v1": _SPRINT_V1}
    R["ground_reaction_force_moving"].params = {
        **R["ground_reaction_force_moving"].params, "reference_force": 250.0,   # 100 N saturates at 1.4 wheels down
    }
    for name in ("action_rate", "smoothness"):
        R[name].params = {**R[name].params, "_relax": 0.8}
    # 3. Speed pays more; flight pays only past a 0.05 s floor (no credit for contact chatter).
    R["sprint_speed"].weight = 2.0
    R["wheel_air_time"].weight = 1.0
    R["wheel_air_time"].params = {**R["wheel_air_time"].params, "min_air": 0.05}
    # 4. The brake itself: |F| x forward skid on grounded wheels, gated by the command.
    R["wheel_brake"] = RewardTermCfg(
        func=xr.wheel_brake, weight=-1e-3,
        params={
            "sensor_name": "wheels_ground_contact",
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "wheel_cfg": SceneEntityCfg(
                "robot", joint_names=tuple(f"{leg}_wheel_joint" for leg in ("FL", "FR", "RL", "RR")),
                preserve_order=True),
            "command_name": "twist", "v0": _SPRINT_V0, "v1": _SPRINT_V1, "max_slip": 2.0,
        },
    )


def dhav1w_phase3_sprint_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Phase3-EvalContact plus :func:`_sprint_rewards` and looser speed-exam raise gates
    (fall 0.08 -> 0.15, abs err 0.35 -> 0.50: both were shut on 9799's run and on the
    EvalContact fine-tune, which held the cap at 3.3-3.5 with 13-15 % falls at the cap).
    Obs, actions and the actor are the Phase3 ones, so a Phase3 checkpoint resumes into it."""
    cfg = dhav1w_phase3_eval_contact_env_cfg(play=play, stage=stage)
    _sprint_rewards(cfg.rewards)
    if "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params, "max_fall_frac_up": 0.15, "max_abs_err_up": 0.50,
        }
    return cfg
