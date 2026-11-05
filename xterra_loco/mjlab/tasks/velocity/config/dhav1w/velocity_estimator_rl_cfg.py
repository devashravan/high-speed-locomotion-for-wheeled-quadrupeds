"""RL config for the DHAV-1W velocity-estimator actor.

Concurrent body-velocity estimator (Zhou, Liu & Wang, IROS 2025): an MLP reads
the actor's own history with the command terms sliced out and regresses the
body-frame linear velocity; the detached estimate is appended to the actor
MLP's input (``rl/velocity_estimator.py``). The algorithm is stock PPO plus a
supervised estimator step with its own Adam (``rl/velocity_estimator_ppo.py``).

Builds on :func:`.rl_cfg.dhav1w_phase1_ppo_runner_cfg` and swaps only the actor
and the algorithm; widths, activation, PPO constants, rollout length, critic,
action std cap and ``clip_actions`` are the phase1 values, so a comparison
against the Phase1 MLP task differs only in the actor/algorithm.

Architecture change: train from scratch, and commit the config together with
the checkpoint it produced (README section 1).
"""

import copy
import dataclasses

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from xterra_loco.mjlab.rl.config import VelocityEstimatorModelCfg, VelocityEstimatorPpoCfg
from xterra_loco.mjlab.rl.runner import XTerraVelocityEstimatorRunner

from .rl_cfg import _assert_dhav1w_deploy_contract, dhav1w_phase1_ppo_runner_cfg


class Dhav1wVelocityEstimatorRunner(XTerraVelocityEstimatorRunner):
    """Velocity-estimator runner that asserts the dhav1w deploy contract at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


def dhav1w_velocity_estimator_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Phase1's runner cfg with the velocity-estimator actor.

    Same widths, activation (ELU) and PPO constants as phase1; the actor MLP
    reads ``[360-d actor obs, 3-d velocity estimate]``.
    """
    # Deep copy: the base cfg shares one critic and one algorithm object
    # across every config built from it.
    cfg = copy.deepcopy(dhav1w_phase1_ppo_runner_cfg())
    cfg.actor = VelocityEstimatorModelCfg(
        **{f.name: getattr(cfg.actor, f.name)
           for f in dataclasses.fields(RslRlModelCfg) if f.name != "class_name"}
    )
    cfg.algorithm = VelocityEstimatorPpoCfg(
        **{f.name: getattr(cfg.algorithm, f.name)
           for f in dataclasses.fields(RslRlPpoAlgorithmCfg) if f.name != "class_name"}
    )
    # The runner writes a TorchScript ``model_<N>_jit.pt`` next to every
    # ``model_<N>.pt`` (xTerra's evaluator loads non-MLP actors only that
    # way). mjlab's default pattern ``model_.*.pt`` matches both and its
    # sort puts the jit file on top, so ``--resume`` would try to load
    # TorchScript as a checkpoint. Only digits before ``.pt`` resume.
    cfg.load_checkpoint = r"model_\d+\.pt"
    cfg.experiment_name = "mjlab/dhav1w_velocity_estimator"
    return cfg
