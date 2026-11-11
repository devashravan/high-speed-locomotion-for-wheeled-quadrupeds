"""MoE runner cfg with the leg action std capped at 0.30 and ``entropy_coef``
back to 0.001.

On top of :func:`.moe_sprint_entropy_rl_cfg.dhav1w_moe_sprint_entropy_ppo_runner_cfg`
(``project_std``, wheel std capped at 0.25, ``entropy_coef`` 0.002). In the
SprintTrotBarrier run ``Loss/entropy`` rose 0 -> 4.0 and the leg stds
0.22 -> 0.30-0.39 (hip dims highest, still rising); ``smoothness`` went
-0.15 -> -0.21, ``action_rate`` -0.20 -> -0.25, at-cap falls 8 -> 11 %, and
model_19199's push recovery in sim2sim fell to 50 (model_19000: 95). 0.30 is
about where the legs sat at model_19000. Network, observations and actions
are unchanged, so a SprintTrotBarrier checkpoint resumes onto it; its first
update brings the leg dims to 0.30.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_sprint_entropy_rl_cfg import dhav1w_moe_sprint_entropy_ppo_runner_cfg

LEG_STD_MAX = 0.30
ENTROPY_COEF = 0.001


def dhav1w_moe_sprint_leg_std_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_sprint_entropy_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.leg_std_max = LEG_STD_MAX
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    return cfg
