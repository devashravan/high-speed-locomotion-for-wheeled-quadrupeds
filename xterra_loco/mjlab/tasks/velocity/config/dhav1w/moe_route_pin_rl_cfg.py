"""MoeRoutePPO runner cfg with the routing loss held at 0.5 instead of annealed
to 0.05.

On top of :func:`.moe_route_rl_cfg.dhav1w_moe_route_ppo_runner_cfg`. HANDOFF
(arXiv:2606.06493, Sec. III-D/F) keeps its supervised routing loss at 0.5 for
the whole run, and its labelled expert takes 92 % of the gate where the label
is on and 5 % elsewhere, while its two unlabelled experts sit at 0.40-0.49
each. Without such a signal soft gates drift to uniform (CMoE,
arXiv:2603.03067) and output-blended experts collapse to one cluster (Yuan &
Li, Front. Robot. AI 2022, Sec. 6.2). The label (measured |v_x|, 3.8 m/s,
width 0.2), the mirror loss and the routing are unchanged: this is the
top-1 arm of the routing comparison, :mod:`.moe_blend_rl_cfg` the dense one.

A SprintTrotLean checkpoint carries ``moe_route_state``, so loading it does
not copy the experts again. Same network: it resumes onto this cfg.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_route_rl_cfg import dhav1w_moe_route_ppo_runner_cfg

ROUTE_COEF = 0.5


def dhav1w_moe_route_pin_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_route_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.route_coef_start = ROUTE_COEF
    cfg.algorithm.route_coef_end = ROUTE_COEF
    return cfg
