"""MoE runner cfg for SprintTrotRefScratchH30Phase, trained from scratch.

On top of :func:`.moe_fly_trot_explore_h30_phase_rl_cfg.dhav1w_moe_fly_trot_explore_h30_phase_ppo_runner_cfg`
(same actor: 2-expert MoE, velocity and gait-phase estimators, 30-frame
history; same PPO, routing, mirror loss and exploration caps). Changes that a
resume could not make:

* ``critic.obs_normalization``: the critic's inputs now mix height scans,
  contact forces, payload, friction and push wrenches of very different scales;
  mjlab's own velocity tasks normalise both networks (``go1/rl_cfg.py``). The
  actor stays unnormalised (its JIT export and deploy.yaml carry no normaliser).
* ``algorithm.tie_until_fast_share``: the speed-supervised gate sends states
  faster than 3.8 m/s to the high expert, which gets no samples until the speed
  curriculum reaches them. Until 1% of a batch moves faster than 3.6 m/s it is
  re-copied from the low expert after every update, the sparse upcycling the
  lineage did once at load (``moe_route_ppo.py``).
* ``max_iterations``: the lineage reached its gait over ~39k iterations in many
  stages; one run gets ``MAX_ITERATIONS``, stopped by hand when it plateaus.
* ``save_interval`` 100 -> ``SAVE_INTERVAL``: the server account's 320 GB quota;
  a 30-frame checkpoint plus its JIT export every 100 iterations would be ~10 GB
  over the run.
* Its own experiment, ``mjlab/dhav1w_moe_ref_scratch``.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_fly_trot_explore_h30_phase_rl_cfg import dhav1w_moe_fly_trot_explore_h30_phase_ppo_runner_cfg

EXPERIMENT_NAME = "mjlab/dhav1w_moe_ref_scratch"
MAX_ITERATIONS = 30000
SAVE_INTERVAL = 200
TIE_UNTIL_FAST_SHARE = 0.01


def dhav1w_moe_ref_scratch_h30_phase_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_fly_trot_explore_h30_phase_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.critic.obs_normalization = True
    cfg.algorithm.tie_until_fast_share = TIE_UNTIL_FAST_SHARE
    cfg.max_iterations = MAX_ITERATIONS
    cfg.save_interval = SAVE_INTERVAL
    cfg.experiment_name = EXPERIMENT_NAME
    return cfg
