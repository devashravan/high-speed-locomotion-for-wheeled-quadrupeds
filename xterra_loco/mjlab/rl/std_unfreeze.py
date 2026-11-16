"""Un-freeze a checkpointed action std that sits above the run's ``std_range`` cap.

rsl_rl's ``GaussianDistribution.update`` builds the Normal from
``std_param.clamp(*std_range)`` (or the log-space equivalent). Above the cap the clamp's
gradient is zero, so the entropy bonus and the surrogate loss can never move that entry:
it stays pinned at the cap for the whole run. model_11000's four wheel entries
(0.882 / 0.853 / 0.895 / 1.030) are bit-identical to model_9799's for that reason, and a
0.4 cap on model_11000 would pin 12 of its 16 entries at exactly 0.4.

:func:`unfreeze_clamped_std` pulls every entry above the cap to ``frac * cap`` (inside the
range, so the gradient reaches it again) and zeroes those entries' Adam moments. Entries
already inside the range are left untouched, so a checkpoint saved under the same cap
loads unchanged.

Ported unchanged from Soumil's ``tg-teacher-wip`` (commit ``1edbb43``). Our
gait_sprint2 run hit exactly this: it lowered the cap 0.5 -> 0.35 while
warm-starting from gait_sprint ``model_700`` (std ~0.5), so those entries sat at
0.35 with zero gradient for the whole run. Called from
``XTerraOnPolicyRunner.load`` (warm start and resume).
"""
from __future__ import annotations

import math

import torch


def unfreeze_clamped_std(distribution, optimizer: torch.optim.Optimizer | None = None,
                         frac: float = 0.9) -> list[int]:
    """Move std entries above ``distribution.std_range[1]`` to ``frac`` x the cap.

    Returns the moved indices (empty when nothing was above the cap, or when the
    distribution has no learnable std).
    """
    assert 0.0 < frac < 1.0, frac
    cap = float(distribution.std_range[1])
    if getattr(distribution, "std_type", "scalar") == "log":
        param = getattr(distribution, "log_std_param", None)
        limit, target = math.log(cap), math.log(frac * cap)
    else:
        param = getattr(distribution, "std_param", None)
        limit, target = cap, frac * cap
    if param is None or not param.requires_grad:
        return []
    above = param.detach() > limit
    idx = torch.nonzero(above).flatten().tolist()
    if not idx:
        return []
    with torch.no_grad():
        param[above] = target
    if optimizer is not None:
        state = optimizer.state.get(param, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key][above] = 0.0
    return idx
