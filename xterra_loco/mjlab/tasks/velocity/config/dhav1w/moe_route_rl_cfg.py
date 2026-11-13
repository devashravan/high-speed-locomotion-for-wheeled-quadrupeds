"""SprintTrot MoE runner cfg with a speed-supervised gate, a one-shot expert
copy and a mirror loss (``rl/moe_route_ppo.MoeRoutePPO``).

On top of :func:`.moe_sprint_leg_std_rl_cfg.dhav1w_moe_sprint_leg_std_ppo_runner_cfg`
(wheel std 0.25, leg std 0.30, ``project_std``, ``kl_on_kept_routes``). Evidence
(model_25699 / model_27198): the gate's margin is 0.001-0.011 for every state,
the mean policy runs expert 0 on 98-100 % of steps while stochastic rollouts
give expert 1 40-70 %, and 29-43 % of each rollout changes expert within one
update (KL 9-18 on those states, 0.013 on the rest). See ``moe_route_ppo.py``.

* ``upcycle_from`` 0: expert 0 (the deployed policy) is copied into expert 1
  when a pre-route checkpoint is loaded.
* Routing label ``sigmoid((|v_x| - 3.8) / 0.2)`` on the measured speed: just
  under the 3.87 m/s wheel rolling limit (legs' share of positive work 0.19
  at 3.5 m/s, 0.46 at 5), off the 3.0 / 3.5 m/s cruise commands. Weight
  0.5 -> 0.05 over 1500 updates (HANDOFF's routing weight is 0.5).
* ``moe_aux_coef`` 0: the supervised split is not 50/50, the balance loss
  would pull against the label.
* ``symmetry_coef`` 0.1: mirror loss on the mean action (Yu et al.,
  arXiv:1801.08093). model_25699 turns +0.106 rad/s on a straight 3 m/s
  command and holds its hips ~0.07 rad lopsided; its mirror mismatch is
  0.3-0.6 (mean squared, action units; 32-env CPU smoke run), so at 0.1 the
  term is 0.03-0.06, the size of the surrogate loss (~0.05), not above it.

Start a resume with ``--learning_rate 2e-5`` (where the adaptive schedule
sits for this policy): the schedule restarts at ``learning_rate`` 1e-3 and
the copied expert and the gate have fresh Adam moments, so the first update
otherwise moves the policy by KL ~8 (0.04 with 2e-5; CPU smoke runs).

Same network: a SprintTrot MoE checkpoint resumes onto it.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import MoeRoutePpoCfg

from .moe_sprint_leg_std_rl_cfg import dhav1w_moe_sprint_leg_std_ppo_runner_cfg

ROUTE_V0, ROUTE_WIDTH = 3.8, 0.2  # [m/s]
ROUTE_COEF_START, ROUTE_COEF_END, ROUTE_ANNEAL_ITERS = 0.5, 0.05, 1500
SYMMETRY_COEF = 0.1


def dhav1w_moe_route_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_sprint_leg_std_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    base = cfg.algorithm
    cfg.algorithm = MoeRoutePpoCfg(
        **{k: v for k, v in vars(base).items() if k != "class_name"},
        route_v0=ROUTE_V0, route_width=ROUTE_WIDTH,
        route_coef_start=ROUTE_COEF_START, route_coef_end=ROUTE_COEF_END,
        route_anneal_iters=ROUTE_ANNEAL_ITERS,
        route_high_expert=1, upcycle_from=0, symmetry_coef=SYMMETRY_COEF,
    )
    cfg.algorithm.moe_aux_coef = 0.0
    return cfg
