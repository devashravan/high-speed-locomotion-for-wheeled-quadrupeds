"""MoE fly-trot runner cfg for the 30-frame actor history with a gait-phase estimator.

On top of :func:`.moe_fly_trot_explore_rl_cfg.dhav1w_moe_fly_trot_explore_ppo_runner_cfg`
(same PPO, routing, mirror loss, exploration caps). Two changes, both inside the
network, so the deploy contract is the actor vector alone, as before:

* The input grows with the history (12 -> 30 frames, 720 -> 1800 columns); the
  gate's speed column, the newest commanded vx, moves from (12 - 1) * 3 = 33 to
  (30 - 1) * 3 = 87.
* ``actor.phase_hidden_dims``: a gait-phase estimator (``rl/moe.py``) reads the
  command-free history, as the velocity estimator does, and regresses each leg's
  contact and time since touchdown against the env's ``phase_target`` group; its
  detached estimate joins ``v_hat`` at the gate's and experts' input. Its widths
  are the velocity estimator's; it is trained by its own Adam
  (``algorithm.phase_learning_rate``, the velocity estimator's rate) after the
  PPO epochs and logged as ``Loss/phase/*``.

:class:`Dhav1wMoePhaseRunner` loads 12-frame checkpoints without a phase
estimator (the Rsi / RsiImit runs): the actor is widened to 30 frames, the head
gains the 8 phase columns at zero weight and the phase estimator keeps its fresh
init, so the policy is exactly the checkpoint's at load and a ``--resume``
keeps the optimizer, iteration, curricula and route state
(``rl/history_widen.py``).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_fly_trot_explore_rl_cfg import dhav1w_moe_fly_trot_explore_ppo_runner_cfg
from .moe_stride_h12_rl_cfg import Dhav1wMoeStrideRunner
from .sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h30_phase_env_cfg import ACTOR_HISTORY_LEN

WIDEN_FROM = 12  # donor actor history accepted at load [frames]
SPEED_OBS_INDEX = (ACTOR_HISTORY_LEN - 1) * 3


class Dhav1wMoePhaseRunner(Dhav1wMoeStrideRunner):
    """:class:`Dhav1wMoeStrideRunner` that widens 12-frame checkpoints to this task's history
    and adds the gait-phase estimator."""

    widen_from = WIDEN_FROM


def dhav1w_moe_fly_trot_explore_h30_phase_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    if cfg.actor.estimator_hidden_dims is None:
        raise ValueError("the phase estimator follows the velocity estimator's widths; use an estimator cfg")
    cfg.actor.speed_obs_index = SPEED_OBS_INDEX
    cfg.actor.phase_hidden_dims = tuple(cfg.actor.estimator_hidden_dims)
    cfg.actor.phase_activation = cfg.actor.estimator_activation
    cfg.algorithm.phase_learning_rate = cfg.algorithm.estimator_learning_rate
    return cfg
