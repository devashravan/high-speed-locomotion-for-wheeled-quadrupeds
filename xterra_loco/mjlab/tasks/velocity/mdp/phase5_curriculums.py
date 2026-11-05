"""Phase5 curriculum terms. Builds on :mod:`.curriculums` without changing it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .curriculums import speed_from_tracking

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def speed_from_tracking_rel_above(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    abs_err_free_above: float = 3.4,
    **kwargs,
) -> dict[str, torch.Tensor]:
    """:func:`.curriculums.speed_from_tracking`, relative-error-only above a cap.

    While the cap is at or below ``abs_err_free_above`` (m/s) this is exactly
    ``speed_from_tracking(**kwargs)``. Above it the absolute-error limits
    (``promote_abs_err``, ``max_abs_err_up``, ``max_abs_err_down``) are switched
    off, so only the relative at-cap error and the fall fraction raise or lower
    the cap. Past the wheels' rolling limit a fixed m/s bar would hold the cap
    while the leg-push gait is still being learned.

    With ``promote_abs_err = 0`` the parent's tests reduce to
    ``err_ok = rel_err < promote_err`` and ``err_bad = rel_err > demote_err``.
    """
    cap = getattr(env, "_xt_speed_cap_x", None)
    if cap is not None and cap > abs_err_free_above:
        kwargs = {**kwargs, "promote_abs_err": 0.0,
                  "max_abs_err_up": None, "max_abs_err_down": None}
    return speed_from_tracking(env, env_ids, command_name, **kwargs)
