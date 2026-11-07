"""RL config for the DHAV-1W VPIES actor without scaffold (Ma et al., RA-L 2026).

Builds on :func:`.rl_cfg.dhav1w_phase1_ppo_runner_cfg` and swaps only the actor
(dual-timescale history encoders + velocity estimator, ``VpiesActorCfg``) and
the algorithm (PPO + estimator step, ``VpiesPpoCfg``). PPO constants, rollout
length, critic, action std cap and ``clip_actions`` are the phase1 values, so a
comparison against the Phase1 MLP task differs only in the actor/algorithm.

Architecture change: train from scratch, and commit the config together with
the checkpoint it produced (README section 1).
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import VpiesActorCfg, VpiesPpoCfg
from xterra_loco.mjlab.rl.runner import XTerraVpiesRunner

from .rl_cfg import _assert_dhav1w_deploy_contract, dhav1w_phase1_ppo_runner_cfg


class Dhav1wVpiesRunner(XTerraVpiesRunner):
    """VPIES runner that asserts the dhav1w deploy contract at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


def dhav1w_vpies_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    # Deep copy: the base cfg shares one critic and one algorithm object
    # across every config built from it.
    cfg = copy.deepcopy(dhav1w_phase1_ppo_runner_cfg())
    base_actor = cfg.actor
    cfg.actor = VpiesActorCfg(
        hidden_dims=base_actor.hidden_dims,
        activation=base_actor.activation,
        obs_normalization=base_actor.obs_normalization,
        distribution_cfg=dict(base_actor.distribution_cfg),
        # Left/right equivariant mean action: no built-in turn on a straight
        # command (soumil's model_7299 drifted +0.089 rad/s at 3 m/s without it).
        mirror=True,
    )
    base_alg = cfg.algorithm
    cfg.algorithm = VpiesPpoCfg(**{k: v for k, v in vars(base_alg).items() if k != "class_name"})
    cfg.experiment_name = "mjlab/dhav1w_vpies_wo_scaffold"
    return cfg
