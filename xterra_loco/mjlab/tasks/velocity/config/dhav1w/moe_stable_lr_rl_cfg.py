"""MoE runner cfg whose adaptive learning rate is not pinned by re-routing.

In the M3bEst / M3Est runs ``Loss/learning_rate`` sat at the 1e-5 floor from
about iteration 1000 on. With top-1 routing a state whose expert changes
during the update gets another expert's mean outright; its KL is large however
small the step, and averaged into the minibatch KL it keeps the KL above
2 x ``desired_kl`` so the schedule divides the LR every minibatch.

On top of :func:`.moe_rl_cfg.dhav1w_moe_ppo_runner_cfg`:

* ``kl_on_kept_routes``: the LR schedule reads the KL of the states that kept
  their rollout expert (``MoePPO``); both KLs are logged (``moe/kl_all``,
  ``moe/kl_kept``).
* ``entropy_coef`` 0.01 -> 0.005: the action std rose all run (entropy
  12.3 -> 14.9) while the LR was frozen.

Network, observations and actions are unchanged: a checkpoint of the matching
``dhav1w_moe_ppo_runner_cfg`` row resumes onto this cfg (same experiment name).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_rl_cfg import dhav1w_moe_ppo_runner_cfg


def dhav1w_moe_stable_lr_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.kl_on_kept_routes = True
    cfg.algorithm.entropy_coef = 0.005
    return cfg
