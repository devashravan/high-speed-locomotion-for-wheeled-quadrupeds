"""Dense-routing MoeRoutePPO runner cfg (mirror loss 0.3) for the 12-frame
actor history, and the runner that resumes 6-frame checkpoints onto it.

On top of :func:`.moe_blend_sym_rl_cfg.dhav1w_moe_blend_sym_ppo_runner_cfg`.
Widths, activations and the algorithm are unchanged; the network input grows
with the history (gate, experts and velocity estimator read the whole actor
vector). The gate's speed column, the newest commanded vx, moves from
(6 - 1) * 3 = 15 to (12 - 1) * 3 = 33 (the command term comes first, 3 values
per frame).

:class:`Dhav1wMoeHistoryRunner` widens a 6-frame checkpoint at load
(:class:`xterra_loco.mjlab.rl.runner.XTerraMoeHistoryRunner`): the policy is
exactly the donor's, and a ``--resume`` keeps the optimizer moments, iteration,
speed and terrain curricula and the routing state.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.runner import XTerraMoeHistoryRunner

from .moe_blend_sym_rl_cfg import dhav1w_moe_blend_sym_ppo_runner_cfg
from .rl_cfg import _assert_dhav1w_deploy_contract
from .sprint_trot_spec_no_slope_h12_env_cfg import ACTOR_HISTORY_LEN

WIDEN_FROM = 6  # donor actor history accepted at load [frames]
SPEED_OBS_INDEX = (ACTOR_HISTORY_LEN - 1) * 3


class Dhav1wMoeHistoryRunner(XTerraMoeHistoryRunner):
    """MoE runner that asserts the dhav1w deploy contract and widens 6-frame checkpoints."""

    widen_from = WIDEN_FROM

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


def dhav1w_moe_blend_sym_h12_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_blend_sym_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.actor.speed_obs_index = SPEED_OBS_INDEX
    return cfg
