"""Phase7 domain randomization: leg actuator gains and motor strength.

Phase3-6 had no actuator DR (``env_cfgs.py``: mjlab's ``pd_gains`` used to
raise on the wheel actuator). This event touches only the LEG actuator groups
(hip/thigh, calf), at every reset:

* Kp, Kd  x U[kp_range], U[kd_range]   (per env, per joint)
* saturation effort (stall torque) x U[strength_range]   ("motor strength",
  per env, per joint; the torque-speed curve and ``torque_reserve`` follow it)

It is part of RMA's environment-parameter set (Kumar et al., 2021), alongside the
existing payload, COM, wheel friction, encoder bias, actuator delay and pushes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def _uniform(lo: float, hi: float, shape, device) -> torch.Tensor:
    return lo + torch.rand(shape, device=device) * (hi - lo)


def leg_actuator_dr(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    kp_range: tuple[float, float] = (0.85, 1.15),
    kd_range: tuple[float, float] = (0.8, 1.2),
    strength_range: tuple[float, float] = (0.85, 1.1),
    leg_patterns: tuple[str, ...] = ("hip", "thigh", "calf"),
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return
    for act in asset.actuators:
        names = " ".join(getattr(act.cfg, "target_names_expr", ()) or ())
        if not any(p in names for p in leg_patterns) or "wheel" in names:
            continue
        n_j = len(act.target_ids)
        shape = (env_ids.numel(), n_j)
        if getattr(act, "default_stiffness", None) is not None and hasattr(act, "set_gains"):
            kp = act.default_stiffness[env_ids] * _uniform(*kp_range, shape, env.device)
            kd = act.default_damping[env_ids] * _uniform(*kd_range, shape, env.device)
            act.set_gains(env_ids, kp=kp, kd=kd)
        # Motor strength scales the stall torque and the torque cap together, so the
        # whole torque-speed curve shrinks or grows (effort_limit == saturation on the legs).
        s = _uniform(*strength_range, shape, env.device)
        sat = getattr(act, "saturation_effort", None)
        if isinstance(sat, torch.Tensor):
            if not hasattr(act, "_xt_default_saturation"):
                act._xt_default_saturation = sat.clone()
            sat[env_ids] = act._xt_default_saturation[env_ids] * s
        if getattr(act, "default_force_limit", None) is not None and hasattr(act, "set_effort_limit"):
            act.set_effort_limit(env_ids, act.default_force_limit[env_ids] * s)
