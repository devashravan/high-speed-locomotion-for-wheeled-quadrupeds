"""MoeRoutePPO runner cfg with dense routing: the action mean is the
gate-weighted sum of both experts, ``mu = p0 E0 + p1 E1``, instead of the
top-1 expert's output.

On top of :func:`.moe_route_pin_rl_cfg.dhav1w_moe_route_pin_ppo_runner_cfg`
(routing loss held at 0.5); everything else is the top-1 arm's, so the two
runs differ only in ``actor.routing``.

Evidence (``blend_probe.py``, model_30197, training env, 256 envs, constant
straight commands, mean policy):

* The gate follows the soft label: p1 0.31 / 0.53 / 0.68 / 0.80 / 0.86 at
  3.5 / 3.8 / 4 / 4.5 / 5.5 m/s on flat (label 0.18 / 0.45 / 0.68 / 0.83 /
  0.86), so top-1 flips experts between 3.5 and 4.5 m/s.
* The experts are distinct: |E1 - E0| is 1.1-1.4 action std (legs) and
  1.4-1.9 (wheels) at 3-5.5 m/s. ``moe/expert_gap_*`` logs it per speed band;
  it falling toward 0 would mean the blend merged the experts.
* Acting dense with no retraining keeps the speed (3.73 vs 3.71 m/s at 3.8,
  4.75 vs 4.73 at 5.5) and lowers the per-step action change where top-1 flips
  (legs -7 %, wheels -13 % at 3.8 m/s). The action shift at load is at most
  0.43 / 0.50 std (legs / wheels, at 3.8 m/s), 0.12-0.20 above 4.5 m/s.

The weights and their shapes are unchanged, so a SprintTrotLean checkpoint
resumes onto it. The deployed function changes: the exported
``model_<N>_jit.pt`` blends (``_JitMoeActor`` reads ``routing``), so submit
the JIT file of this run together with this cfg (CLAUDE.md, section 1).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_route_pin_rl_cfg import dhav1w_moe_route_pin_ppo_runner_cfg


def dhav1w_moe_blend_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_route_pin_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.actor.routing = "dense"
    return cfg
