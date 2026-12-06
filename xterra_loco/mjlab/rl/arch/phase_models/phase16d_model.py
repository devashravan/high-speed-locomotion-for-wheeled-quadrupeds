"""Phase16d model: p16c_2200's walking actor with a looser, direction-aware wheel cap.

p16c_2200 walks with its legs at low speed (wheels capped at 3 rad/s up to 2 m/s), but
* it holds only 1.2 m/s at a 2 m/s command: the stride alone does not make up for the rolling it lost;
* backward is broken (-0.12 m/s at -1 m/s): the cap took the wheels away and no backward walk was learned.

Phase16d's cap, still inside the policy and exported with it:

    forward  cap(vx) = w_walk (4 rad/s) up to v0 (1.5 m/s), rising linearly to w_max (38) at v1 (3.0 m/s)
    backward cap(vx) = max(forward cap, w_back) with w_back = 15 rad/s (1.3 m/s of rolling)

so walking stays leg-led up to 1.5 m/s, the wheels add speed from there, and backward the wheels
help (the legs still step: the gait reference reverses its stroke). A p16c checkpoint (walk_mix = 1)
loads unchanged; the new numbers take effect at once because they only RELAX its cap.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from xterra_loco.mjlab.rl.arch.phase_models.phase16c_model import WHEEL_SCALE, WalkCapMirrorModel, _ExportWalkCapModel, walk_cap


def walk_cap_signed(vx: torch.Tensor, w_max: float, w_walk: float, v_walk: float, v_roll: float,
                    w_back: float, mix: torch.Tensor) -> torch.Tensor:
    """Wheel cap [rad/s] for a SIGNED commanded vx: Phase16c's cap of |vx|, floored at ``w_back`` backward."""
    c = walk_cap(vx.abs(), w_max, w_walk, v_walk, v_roll, mix)
    return torch.where(vx < 0.0, torch.clamp(c, min=w_back), c)


class BackWalkCapMirrorModel(WalkCapMirrorModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, *, walk_back: float = 15.0, **kwargs) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.walk_back = float(walk_back)

    def cap_for(self, obs) -> torch.Tensor:
        p = self.policy_obs(self.actor_obs(obs))
        vx = p[..., self._cmd_cols[0]]
        w_max = float(self.wheel_cap[3]) * WHEEL_SCALE
        c = walk_cap_signed(vx, w_max, self.walk_wheel, self.walk_v0, self.walk_v1, self.walk_back, self.walk_mix)
        return (c / WHEEL_SCALE).unsqueeze(-1)

    # mean_action: Phase16c's (uncapped mirror mean -> soft cap at self.cap_for(obs)), with the cap above

    def as_jit(self) -> nn.Module:
        if not self.mirror_active:
            raise RuntimeError("BackWalkCapMirrorModel exports with the mirror installed only")
        return _ExportBackWalkCapModel(self)


class _ExportBackWalkCapModel(_ExportWalkCapModel):
    """Deployable mirror policy (own gait clock) with the signed walking wheel cap."""

    def __init__(self, model: BackWalkCapMirrorModel) -> None:
        super().__init__(model)
        self.walk_back: float = model.walk_back

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ph = self.phase.expand(x.shape[0])
        clock = torch.stack((torch.sin(ph), torch.cos(ph)), dim=-1).to(x.dtype)
        a = self.branch(x, clock)
        x_m = x.index_select(-1, self.m_obs_idx) * self.m_obs_sgn
        clock_m = clock.index_select(-1, self.m_ph_idx) * self.m_ph_sgn
        b = self.branch(x_m, clock_m)
        out = 0.5 * (a + b.index_select(-1, self.m_act_idx) * self.m_act_sgn)
        cmd = x.index_select(-1, self.policy_idx).index_select(-1, self.cmd_cols)
        vx_s = cmd[:, 0]
        vx_abs = vx_s.abs()
        w_max = self.wheel_cap[3] * 5.0
        ramp = torch.clamp((vx_abs - self.walk_v0) / (self.walk_v1 - self.walk_v0), 0.0, 1.0)
        c = self.walk_wheel + (w_max - self.walk_wheel) * ramp
        c = w_max + self.walk_mix * (c - w_max)
        c = torch.where(vx_s < 0.0, torch.clamp(c, min=self.walk_back), c)
        cap = (c / 5.0).unsqueeze(-1).expand_as(out)
        sp = torch.nn.functional.softplus
        y = out - sp(self.beta * (out - cap)) / self.beta + sp(self.beta * (-cap - out)) / self.beta
        y = torch.maximum(torch.minimum(y, cap), -cap)
        out = self.wheel_mask * y + (1.0 - self.wheel_mask) * out
        vx = cmd[0, 0].abs()
        f = torch.clamp(self.f0 + self.fk * vx, self.f_min, self.f_max)
        self.phase.copy_(torch.remainder(self.phase + 2.0 * math.pi * f * self.dt, 2.0 * math.pi))
        return self.deterministic_output(out)
