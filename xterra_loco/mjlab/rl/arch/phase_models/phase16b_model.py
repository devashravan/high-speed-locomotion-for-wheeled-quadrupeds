"""Phase16b model: Phase10's mirror actor (the p16_1000 network) with a hard wheel-speed cap.

XTerra's hardware cuts the joint / wheel states over to base states above 40 rad/s of wheel
speed. p16_1000's wheel feed-forward (cmd / R) asks ~58 rad/s at 5 m/s, the deploy clip cuts it to
45 and the wheels run torque-saturated at 40-42 rad/s for half of a 5 m/s dash.

``WheelCapMirrorModel`` saturates the four wheel actions below +-``wheel_cap`` (action units: rad/s /
the wheel action scale, 38 / 5 = 7.6) AFTER the feed-forward and the mirror average, so the
velocity target can never exceed 38 rad/s. The saturation is SMOOTH,
``y = x - softplus(b (x - cap)) / b + softplus(b (-cap - x)) / b`` (b = 4 per action unit: y = x
well inside, y -> cap outside, y(cap) = cap - 0.17), so PPO keeps a gradient on a saturated wheel
and can learn to bring it back under the cap. (A hard clamp has zero gradient there; with the
wheel std free to shrink, the PPO ratio of a shifted wheel action overflowed to inf -> NaN std,
on DOD at iteration ~16.) A hard clamp follows as a safety net; it never binds. The clamp is in training (the mean action PPO
optimises) and in the exported TorchScript, so the deploy contract is unchanged: same 60 x 24
input, same 16 outputs, same deploy.yaml; the targets just never ask for more than 38 rad/s.

A Phase10-16 checkpoint loads unchanged (the cap buffers start from this model). The runner
also floors the wheel std at 0.05 (``Phase16bRunner``), the other half of the NaN fix.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from xterra_loco.mjlab.rl.arch.phase_models.estimator import WHEEL_ACTION_COLS
from xterra_loco.mjlab.rl.arch.phase_models.phase10_model import MirrorPhaseAdaptiveModel, _ExportMirrorPhaseModel
from xterra_loco.mjlab.rl.arch.phase_models.phase7b_model import _ExportPhaseModel


SOFT_BETA = 4.0          # 1 / action units: the knee of the smooth saturation


def _wheel_mask(n: int) -> torch.Tensor:
    m = torch.zeros(n)
    for c in WHEEL_ACTION_COLS:
        m[c] = 1.0
    return m


def soft_cap(x: torch.Tensor, cap: torch.Tensor, mask: torch.Tensor, beta: float) -> torch.Tensor:
    """Smooth saturation of the masked columns below +-cap (finite everywhere; gradient > 0 until fp32
    flattens it, ~2.5 action units past the cap), then a
    hard clamp as a safety net (inactive: the smooth part already stays below cap)."""
    sp = torch.nn.functional.softplus
    y = x - sp(beta * (x - cap)) / beta + sp(beta * (-cap - x)) / beta
    y = torch.maximum(torch.minimum(y, cap), -cap)
    return mask * y + (1.0 - mask) * x


class WheelCapMirrorModel(MirrorPhaseAdaptiveModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, *, wheel_cap: float = 7.6, **kwargs) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.register_buffer("wheel_mask", _wheel_mask(int(output_dim)))
        self.register_buffer("wheel_cap", torch.full((int(output_dim),), float(wheel_cap)))

    def clamp_actions(self, a: torch.Tensor) -> torch.Tensor:
        return soft_cap(a, self.wheel_cap, self.wheel_mask, SOFT_BETA)

    def mean_action(self, obs) -> torch.Tensor:
        return self.clamp_actions(super().mean_action(obs))

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        own = self.state_dict()
        for k in ("wheel_mask", "wheel_cap"):   # a Phase10-16 donor has no cap: keep this model's
            sd[k] = own[k].detach().clone()
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def as_jit(self) -> nn.Module:
        if not self.mirror_active:
            raise RuntimeError("WheelCapMirrorModel exports with the mirror installed only")
        return _ExportWheelCapModel(self)


class _ExportWheelCapModel(_ExportMirrorPhaseModel):
    """Phase10's deployable mirror policy (own gait clock) with the wheel cap on its output."""

    def __init__(self, model: WheelCapMirrorModel) -> None:
        super().__init__(model)
        self.register_buffer("wheel_mask", model.wheel_mask.detach().clone().cpu())
        self.register_buffer("wheel_cap", model.wheel_cap.detach().clone().cpu())
        self.beta: float = SOFT_BETA

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Phase10's forward (TorchScript has no super() calls), then the cap.
        ph = self.phase.expand(x.shape[0])
        clock = torch.stack((torch.sin(ph), torch.cos(ph)), dim=-1).to(x.dtype)
        a = self.branch(x, clock)
        x_m = x.index_select(-1, self.m_obs_idx) * self.m_obs_sgn
        clock_m = clock.index_select(-1, self.m_ph_idx) * self.m_ph_sgn
        b = self.branch(x_m, clock_m)
        out = 0.5 * (a + b.index_select(-1, self.m_act_idx) * self.m_act_sgn)
        sp = torch.nn.functional.softplus
        y = out - sp(self.beta * (out - self.wheel_cap)) / self.beta + sp(self.beta * (-self.wheel_cap - out)) / self.beta
        y = torch.maximum(torch.minimum(y, self.wheel_cap), -self.wheel_cap)
        out = self.wheel_mask * y + (1.0 - self.wheel_mask) * out
        vx = x.index_select(-1, self.policy_idx).index_select(-1, self.cmd_cols)[0, 0].abs()
        f = torch.clamp(self.f0 + self.fk * vx, self.f_min, self.f_max)
        self.phase.copy_(torch.remainder(self.phase + 2.0 * math.pi * f * self.dt, 2.0 * math.pi))
        return self.deterministic_output(out)


__all__ = ["WheelCapMirrorModel", "_ExportWheelCapModel", "_ExportPhaseModel"]
