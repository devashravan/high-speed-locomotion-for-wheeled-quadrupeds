"""MoE H12 runner cfg for training the fly-trot line from scratch.

On top of :func:`.moe_fly_trot_explore_rl_cfg.dhav1w_moe_fly_trot_explore_ppo_runner_cfg`
(same actor: 2-expert MoE with the velocity estimator, 12-frame history; same
PPO, routing and mirror loss). That cfg's exploration limits were set to calm
an already trained sprinter. From scratch (SpeedUnlock, run
2026-11-23_16-24-21_speedunlock_scratch) they stalled the run exactly like
RefScratch (2026-11-21_11-24-11): the stds sat on their caps (wheel 0.25 x the
wheel scale 5 = 1.25 rad/s of noise, leg 0.40) and shrank, entropy 6.1 -> 2.6,
the adaptive LR fell 3.7e-4 -> 1.4e-5, and after 495 iterations the fleet was
still on terrain row 0 with the speed cap at 0.5 and a negative reward. The
same switch RefScratch -> RefScratchExplore
(``moe_ref_scratch_explore_h30_phase_rl_cfg``) fixed it there (row 1.5, cap 1.7
by iteration 1000), together with the scratch settings of
``moe_ref_scratch_h30_phase_rl_cfg``:

* ``entropy_coef`` 0.002 -> ``ENTROPY_COEF``;
* ``std_range`` (1e-6, 0.5) -> ``STD_RANGE`` and the per-group caps off
  (``wheel_std_max``, ``leg_std_max`` = None), so ``init_std`` 1.0 really
  starts at 1.0;
* ``critic.obs_normalization`` on (privileged inputs of very different scales);
* ``algorithm.tie_until_fast_share``: the high-speed expert gets no samples
  until the speed curriculum reaches it, so it is re-copied from the low expert
  until ``TIE_UNTIL_FAST_SHARE`` of a batch is fast;
* ``max_iterations`` ``MAX_ITERATIONS`` (stopped by hand when it plateaus),
  ``save_interval`` ``SAVE_INTERVAL`` (disk quota);
* its own experiment, ``EXPERIMENT_NAME``.

The caps are algorithm settings, not part of the network, so a later sprint
stage can put them back with ``--resume``. Actor network and deploy contract are
unchanged.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_fly_trot_explore_rl_cfg import dhav1w_moe_fly_trot_explore_ppo_runner_cfg

ENTROPY_COEF = 0.01  # was 0.002
STD_RANGE = (1.0e-6, 4.0)  # was (1e-6, 0.5)
TIE_UNTIL_FAST_SHARE = 0.01
MAX_ITERATIONS = 30000
SAVE_INTERVAL = 200
EXPERIMENT_NAME = "mjlab/dhav1w_moe_speed_unlock_scratch"


def dhav1w_moe_fly_trot_scratch_explore_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    cfg.algorithm.wheel_std_max = None
    cfg.algorithm.leg_std_max = None
    dist = copy.deepcopy(cfg.actor.distribution_cfg)
    dist["std_range"] = STD_RANGE
    cfg.actor.distribution_cfg = dist
    cfg.critic.obs_normalization = True
    cfg.algorithm.tie_until_fast_share = TIE_UNTIL_FAST_SHARE
    cfg.max_iterations = MAX_ITERATIONS
    cfg.save_interval = SAVE_INTERVAL
    cfg.experiment_name = EXPERIMENT_NAME
    return cfg
