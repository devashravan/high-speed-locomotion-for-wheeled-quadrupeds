"""SprintTrotRefScratchExploreH30Phase: RefScratchH30Phase with the reward
changes a run from nothing needs.

Why: the RefScratch run (2026-11-21_11-24-11) learned to stand still. After 470
iterations its tracking error equalled the command in every speed band (at-cap
error 0.475 m/s at a 0.5 m/s cap), the speed cap stayed at 0.5 m/s and every
env on row 0, while the mean reward sat at -50: the costs inherited from the
sprint stages (yaw-rate barrier -1.1, yaw / lateral drift -0.9 / -0.4, joint
pose -0.5 per episode) outweighed the forward tracking pay (0.2). The only
from-scratch run in this repo that learned (Phase1) had about half the cost
terms and a linear tracking term.

Changes vs RefScratchH30Phase (``sprint_trot_ref_scratch_h30_phase_env_cfg``):

* ``cost_weights`` curriculum (:func:`curriculums.cost_weight_curriculum`,
  Hwangbo et al. 2019): every cost term starts at ``COST_K0`` = 0.3 of its
  weight and reaches 0.94 by update 1000 and 0.997 by 2000 (``k_d`` 0.997);
  the fall penalty stays at full weight, so falling never gets cheap.
* ``track_lin_vel_x_lin`` (Phase1's term, weight 0.3): ``1 - |cmd_x - v_x| /
  7.5``, a constant pull toward the command across the whole 7.5 m/s envelope.
  The exp kernel's width at a 0.5 m/s command is 0.2 m/s, so standing earns
  exp(-6.25) = 0.002 and rolling at 0.1 m/s 0.007: almost no gradient to move.

The RL cfg (``moe_ref_scratch_explore_h30_phase_rl_cfg.py``) restores Phase1's
exploration. Actor, critic and deploy contract are RefScratchH30Phase's.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_ref_scratch_h30_phase_env_cfg import dhav1w_sprint_trot_ref_scratch_h30_phase_env_cfg

COST_K0 = 0.3
COST_KD = 0.997
COST_STEPS_PER_UPDATE = 24  # the runner's num_steps_per_env
COST_EXCLUDE = ("fall_penalty",)
LIN_TRACK_WEIGHT = 0.3  # Phase1
LIN_TRACK_SCALE = 7.5  # [m/s] >= the widest forward command (speed curriculum x_max)


def dhav1w_sprint_trot_ref_scratch_explore_h30_phase_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_ref_scratch_h30_phase_env_cfg(play=play)
    assert "track_lin_vel_x_lin" not in cfg.rewards and "cost_weights" not in (cfg.curriculum or {})
    cfg.rewards["track_lin_vel_x_lin"] = RewardTermCfg(
        func=xr.track_lin_vel_x_lin,
        weight=LIN_TRACK_WEIGHT,
        params={"command_name": "twist", "scale": LIN_TRACK_SCALE},
    )
    if cfg.curriculum is not None and "speed_levels" in cfg.curriculum:  # training only
        assert cfg.curriculum["speed_levels"].params["x_max"] <= LIN_TRACK_SCALE
        # tracking_weights rescales positive terms only, so the two never touch the same term
        tracked = set(cfg.curriculum["tracking_weights"].params["terms"])
        assert all(cfg.rewards[t].weight > 0 for t in tracked), tracked
        cfg.curriculum["cost_weights"] = CurriculumTermCfg(
            func=curriculums.cost_weight_curriculum,
            params={"k0": COST_K0, "kd": COST_KD, "steps_per_update": COST_STEPS_PER_UPDATE,
                    "exclude": COST_EXCLUDE},
        )
    return cfg
