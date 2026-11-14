"""Dense-routing MoeRoutePPO runner cfg with the mirror loss raised 0.1 -> 0.3.

On top of :func:`.moe_blend_rl_cfg.dhav1w_moe_blend_ppo_runner_cfg`. The mirror
loss (Yu et al., arXiv:1801.08093) charges the squared gap between the mean
action and the mirrored mean action of the mirrored state. model_33196
(SprintTrotSweepWideBlend) still turns right on straight commands, more the
faster it goes (-0.041 rad/s at 6 m/s in sim2sim, 41 m sideways over the
6.5 m/s dash), so its policy is not left-right symmetric where it matters
most. At 0.1 the term was sized to the surrogate loss
(:mod:`.moe_route_rl_cfg`); 0.3 makes symmetry the larger share. The env
side of the same fix is the speed-scaled heading hold in
:mod:`.sprint_trot_spec_env_cfg`.

Weights, shapes and routing are unchanged, so a SprintTrotSweepWideBlend
checkpoint resumes onto it.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_blend_rl_cfg import dhav1w_moe_blend_ppo_runner_cfg

SYMMETRY_COEF = 0.3  # was 0.1


def dhav1w_moe_blend_sym_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_blend_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.symmetry_coef = SYMMETRY_COEF
    return cfg
