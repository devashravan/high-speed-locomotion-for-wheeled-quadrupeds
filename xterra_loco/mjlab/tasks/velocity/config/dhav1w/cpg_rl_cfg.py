"""RL config for the CPG ablation (E0-E5s).

Builds on :func:`.rl_cfg.dhav1w_phase1_ppo_runner_cfg`: the same MLP actor and
critic widths, PPO constants and ``clip_actions``. Only the experiment name
changes, so every E run logs under one folder (``--run_name e<k>_s<seed>``).

``Dhav1wCpgRunner`` is the phase1 runner plus the appended-critic warm start
(``XTerraAppendedCriticRunner``): a donor whose critic is exactly the four CPG
inputs narrower is widened with zeroed columns. The actor is not changed.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.runner import XTerraAppendedCriticRunner

from .rl_cfg import _assert_dhav1w_deploy_contract, dhav1w_phase1_ppo_runner_cfg


class Dhav1wCpgRunner(XTerraAppendedCriticRunner):
    """Appended-critic runner that asserts the dhav1w deploy contract."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


def dhav1w_cpg_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    # Deep copy: the base cfg shares one critic and one algorithm object.
    cfg = copy.deepcopy(dhav1w_phase1_ppo_runner_cfg())
    cfg.experiment_name = "mjlab/dhav1w_cpg_hybrid"
    return cfg
