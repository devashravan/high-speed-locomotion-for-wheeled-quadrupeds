"""Hardware-ready line: the Constraints-as-Terminations (CaT) observation (hw-clean).

``hw_cat_delta`` extends :func:`.observations.cat_constraint_delta` (motor
operating region, calf speed and stop, tilt, hip tuck, wheel gap) with the
speed-band flight budget and the body-rise cap of ``hw_rewards``:

    delta = p_max * clip(max(c_base, c_flight, c_rise), 0, 1)

It goes in its own observation group (``cat``), read by ``rl/cat_ppo.py`` only;
neither the actor nor the critic sees it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .hw_rewards import body_rise_excess, flight_budget_excess
from .observations import cat_constraint_delta

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["hw_cat_delta"]


def hw_cat_delta(
    env: "ManagerBasedRlEnv",
    p_max: float = 0.05,
    base_params: dict | None = None,
    flight_params: dict | None = None,
    rise_params: dict | None = None,
) -> torch.Tensor:
    """``[B, 1]`` CaT termination probability; ``*_params`` None switches a part off."""
    c = cat_constraint_delta(env, p_max=1.0, **(base_params or {}))[:, 0]
    if flight_params is not None:
        c = torch.maximum(c, flight_budget_excess(env, **flight_params))
    if rise_params is not None:
        c = torch.maximum(c, body_rise_excess(env, **rise_params))
    return (float(p_max) * torch.clamp(c, 0.0, 1.0)).unsqueeze(1)
