"""MoE runner cfg with a per-state gate entropy loss, so each routing decision
is confident and the experts specialise.

On top of :func:`.moe_sprint_leg_std_rl_cfg.dhav1w_moe_sprint_leg_std_ppo_runner_cfg`.
In the SprintTrotExam run (19003-21999) the gate never chose: mean per-state
gate entropy 0.691 (maximum ln 2 = 0.693), batch-mean use 0.50 / 0.50 (the
load-balancing loss at its minimum, -0.692), 22 -> 35 % of the rollout changed
expert within one update, and those states' KL was ~11.7 against 0.013 for the
states that kept theirs. Routing by speed: 86 % to expert 1 below 1 m/s,
54 / 46 above 3.44 m/s; by terrain 62-72 % to expert 1 on every column. Only
standing / slow had an owner.

``moe_gate_entropy_coef`` 0.01, the load-balancing weight: the joint minimum
is a one-hot gate with balanced use. Network, observations and actions are
unchanged, so a SprintTrotExam checkpoint resumes onto it (the gate weights are
kept; only their loss changes).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_sprint_leg_std_rl_cfg import dhav1w_moe_sprint_leg_std_ppo_runner_cfg

GATE_ENTROPY_COEF = 0.01


def dhav1w_moe_gate_sharp_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_sprint_leg_std_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.moe_gate_entropy_coef = GATE_ENTROPY_COEF
    return cfg
