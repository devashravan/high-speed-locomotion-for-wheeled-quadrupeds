"""MoE fly-trot runner cfg with a gait-phase estimator at the 12-frame history.

On top of :func:`.moe_fly_trot_explore_rl_cfg.dhav1w_moe_fly_trot_explore_ppo_runner_cfg`
(same PPO, routing, mirror loss, exploration caps, 12-frame input, speed column
33). One change, inside the network: ``actor.phase_hidden_dims``, a gait-phase
estimator (``rl/moe.py``) that reads the command-free history, as the velocity
estimator does, and regresses each leg's contact and time since touchdown
against the env's ``phase_target`` group; its detached estimate joins ``v_hat``
at the gate's and experts' input (8 more head columns). Its widths are the
velocity estimator's; it is trained by its own Adam
(``algorithm.phase_learning_rate``, the velocity estimator's rate) after the
PPO epochs and logged as ``Loss/phase/*``.

The actor input (720 columns) and ``deploy.yaml`` are unchanged, but the actor
network is not: commit it with the checkpoint it produces. Checkpoints without a
phase estimator (Rsi / RsiImit) resume through ``Dhav1wMoeStrideRunner``: the
head gains the 8 columns at zero weight and the estimator keeps its fresh init,
so the policy is exactly the checkpoint's at load (``rl/history_widen.py``).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_fly_trot_explore_rl_cfg import dhav1w_moe_fly_trot_explore_ppo_runner_cfg


def dhav1w_moe_fly_trot_explore_h12_phase_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    if cfg.actor.estimator_hidden_dims is None:
        raise ValueError("the phase estimator follows the velocity estimator's widths; use an estimator cfg")
    cfg.actor.phase_hidden_dims = tuple(cfg.actor.estimator_hidden_dims)
    cfg.actor.phase_activation = cfg.actor.estimator_activation
    cfg.algorithm.phase_learning_rate = cfg.algorithm.estimator_learning_rate
    return cfg
