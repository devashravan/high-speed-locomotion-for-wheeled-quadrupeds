"""RL config for the DHAV-1W VPIES actor without scaffold (Ma et al., RA-L 2026).

Builds on :func:`.rl_cfg.dhav1w_phase1_ppo_runner_cfg` and swaps only the actor
(dual-timescale history encoders + velocity estimator, ``VpiesActorCfg``) and
the algorithm (PPO + estimator step, ``VpiesPpoCfg``). PPO constants, rollout
length, critic, action std cap and ``clip_actions`` are the phase1 values, so a
comparison against the Phase1 MLP task differs only in the actor/algorithm.

PPO schedule per phase (soumil's CHANGES.md, sections 1 and stages 2, 5c, 8):
the builder takes the entropy bonus, the action std cap and initial std, and
the learning rate, and each phase's task passes its own (``__init__.py``):

  - Phase 1 (from scratch): entropy 0.005, std cap 0.6, init std 0.6, lr 1e-3.
    The baseline's 0.01 / 4.0 let the wheel std grow to +-20 rad/s of target
    noise (wheel scale 5.0), and at-cap falls were exploration noise. The init
    std sits at the cap: above it the clamp zeroes the std's gradient.
  - Phases 2+ (warm start): entropy 0.003, std cap 0.5, lr 1e-4. A warm start
    has a fresh Adam, which at 1e-3 moves every weight by ~lr per step whatever
    the gradient (soumil: 5.3 -> 2.7 m/s in three updates; 1e-4 kept it). The
    adaptive KL schedule raises it again once the policy is steady.
  - Final polish: entropy 0.001, std cap 0.4.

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


def dhav1w_vpies_ppo_runner_cfg(
    entropy_coef: float = 0.005,
    std_cap: float = 0.6,
    init_std: float = 0.6,
    learning_rate: float = 1.0e-3,
) -> RslRlOnPolicyRunnerCfg:
    """VPIES runner cfg; defaults are Phase 1's (see the module docstring)."""
    # Deep copy: the base cfg shares one critic and one algorithm object
    # across every config built from it.
    cfg = copy.deepcopy(dhav1w_phase1_ppo_runner_cfg())
    base_actor = cfg.actor
    cfg.actor = VpiesActorCfg(
        hidden_dims=base_actor.hidden_dims,
        activation=base_actor.activation,
        obs_normalization=base_actor.obs_normalization,
        distribution_cfg={
            **base_actor.distribution_cfg,
            "init_std": float(init_std),
            "std_range": (1e-6, float(std_cap)),
        },
        # Left/right equivariant mean action: no built-in turn on a straight
        # command (soumil's model_7299 drifted +0.089 rad/s at 3 m/s without it).
        mirror=True,
    )
    base_alg = cfg.algorithm
    cfg.algorithm = VpiesPpoCfg(**{k: v for k, v in vars(base_alg).items() if k != "class_name"})
    cfg.algorithm.entropy_coef = float(entropy_coef)
    cfg.algorithm.learning_rate = float(learning_rate)
    # The runner writes model_<N>_jit.pt next to every model_<N>.pt; mjlab's
    # default pattern model_.*.pt sorts the jit file first, so --resume would
    # load TorchScript as a checkpoint. Only digits before .pt resume.
    cfg.load_checkpoint = r"model_\d+\.pt"
    cfg.experiment_name = "mjlab/dhav1w_vpies_wo_scaffold"
    return cfg
