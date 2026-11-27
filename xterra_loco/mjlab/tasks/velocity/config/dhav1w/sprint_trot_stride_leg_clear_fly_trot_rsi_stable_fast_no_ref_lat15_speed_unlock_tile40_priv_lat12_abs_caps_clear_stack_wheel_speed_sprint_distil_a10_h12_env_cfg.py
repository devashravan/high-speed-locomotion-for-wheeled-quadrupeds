"""...ClearStackWheelSpeedSprintDistilA10: the csw_sprint env (M.31) plus the two training-only observation groups
the A10 distillation loss reads (DISTIL_PROGRESS.md §4, ``xterra_loco.mjlab.rl.kickstart_ppo.KickstartPPO``).

* ``teacher_a10``: the actor's 7 terms (same functions, params, scales and order, so the same 60 values per frame)
  at A10's history of 50 frames, term-major, oldest first: A10's (N, 3000) input (its deploy.yaml lists the same
  terms, scales and layout; only the history differs). Noise-free (``enable_corruption=False``), so the labels
  are the teacher's clean answer; the encoder bias stays (``joint_pos`` ``biased=True``), as on the robot.
* ``distill_route``: per-env routing facts (:func:`..mdp.observations.distill_route`, 7 values): flat column,
  stack episode, payload, actuator lag, command.

Neither feeds the actor or the critic (``obs_groups`` unchanged), so the networks, ``deploy.yaml`` and every
checkpoint of the csw_sprint run load as they are. Rewards, terrain, curricula, commands and events are untouched:
with ``KickstartPPO``'s coefficients at 0 this is the csw_sprint task.
"""

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg,
)

TEACHER_HISTORY_LEN = 50  # A10 agent.yaml history_long
TEACHER_TERRAINS = ("flat",)  # A10 passes every flat case and 5/18 terrain cases (§3.2)


def apply_distil_groups(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Add ``teacher_a10`` and ``distill_route`` to any env with the deploy-contract actor group."""
    assert "teacher_a10" not in cfg.observations and "distill_route" not in cfg.observations
    teacher = copy.deepcopy(cfg.observations["actor"])
    teacher.history_length = TEACHER_HISTORY_LEN
    teacher.enable_corruption = False
    teacher.flatten_history_dim = True
    cfg.observations["teacher_a10"] = teacher
    cfg.observations["distill_route"] = ObservationGroupCfg(
        terms={
            "route": ObservationTermCfg(
                func=xo.distill_route, params={"command_name": "twist", "terrains": TEACHER_TERRAINS},
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_distil_groups(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg(play=play))
