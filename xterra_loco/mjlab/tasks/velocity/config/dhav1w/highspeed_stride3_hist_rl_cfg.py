"""Runner cfg for the ``highspeed_stride3_hist`` task (see ``highspeed_stride3_hist_env_cfg.py``).

:func:`.highspeed_stride3_rl_cfg.dhav1w_highspeed_stride3_ppo_runner_cfg` (the
staged symmetry PPO) with a short schedule: the donor (a ``highspeed_stride3``
checkpoint extended to 16 frames by ``scripts/mjlab/extend_history.py``) is
already symmetric, so augmentation starts after 50 updates. Widths,
activation and critic are unchanged; the actor and estimator inputs grow with
the history (an architecture change, see the env cfg).
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_rl_cfg import dhav1w_highspeed_stride3_ppo_runner_cfg


def dhav1w_highspeed_stride3_hist_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride3_ppo_runner_cfg())
    cfg.algorithm.mirror_loss_ramp = 50
    cfg.algorithm.augment_start = 50
    cfg.max_iterations = 2_500
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_hist"
    return cfg
