"""Phase16c model: walk with the legs at low speed, roll only to gain speed.

p16b_2700 still rolls on its wheels at 1-3 m/s (thigh/calf motion 0.2-0.6 deg) and turns on its
wheels, which is where its yaw shake comes from. Phase16b rewarded stepping, and the policy
earned those rewards by holding the reference pose without lifting a foot. Phase16c removes the
option instead: the wheel targets are capped by the COMMANDED speed, inside the policy

    cap(vx) = w_walk                              |vx| <= v_walk      (3 rad/s = 0.26 m/s of rolling)
            = w_walk -> w_max  linearly           v_walk .. v_roll    (2.0 .. 3.5 m/s)
            = w_max                               |vx| >= v_roll      (38 rad/s, Phase16b's cap)

so at 0-2 m/s (and when turning on the spot) the legs must carry the robot: a walking gait with
the wheels nearly braked; above 2 m/s the wheels come in to add speed. The cap is smooth
(softplus, like Phase16b) and exported in the TorchScript file, so the deploy contract is unchanged.

``walk_mix`` (0 -> 1) blends from Phase16b's flat 38 rad/s cap to the walking cap; ``WalkPPO``
raises it by 1 / ``walk_ramp_updates`` per update, so the warm-started rolling policy is not
thrown off a cliff. It is a buffer: saved in checkpoints and restored on resume.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from xterra_loco.mjlab.rl.arch.phase_models.phase7_adaptive import AdaptivePPO
from xterra_loco.mjlab.rl.arch.phase_models.phase16b_model import SOFT_BETA, WheelCapMirrorModel, _ExportWheelCapModel

WHEEL_SCALE = 5.0           # rad/s per action unit (deploy.yaml wheel scale)


def walk_cap(vx_abs: torch.Tensor, w_max: float, w_walk: float, v_walk: float, v_roll: float,
             mix: torch.Tensor) -> torch.Tensor:
    """Wheel cap [rad/s] for a commanded |vx|, blended by ``mix`` from the flat ``w_max``."""
    ramp = ((vx_abs - v_walk) / max(v_roll - v_walk, 1e-6)).clamp(0.0, 1.0)
    c = w_walk + (w_max - w_walk) * ramp
    return w_max + mix * (c - w_max)


class WalkCapMirrorModel(WheelCapMirrorModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, *, walk_wheel: float = 3.0,
                 walk_v0: float = 2.0, walk_v1: float = 3.5, **kwargs) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.walk_wheel, self.walk_v0, self.walk_v1 = float(walk_wheel), float(walk_v0), float(walk_v1)
        self.register_buffer("walk_mix", torch.zeros(()))

    def set_walk_mix(self, v: float) -> None:
        self.walk_mix.fill_(float(min(max(v, 0.0), 1.0)))

    def cap_for(self, obs) -> torch.Tensor:
        """Per-sample wheel cap in action units, [N, 1]."""
        p = self.policy_obs(self.actor_obs(obs))
        vx = p[..., self._cmd_cols[0]].abs()
        w_max = float(self.wheel_cap[3]) * WHEEL_SCALE
        return (walk_cap(vx, w_max, self.walk_wheel, self.walk_v0, self.walk_v1, self.walk_mix)
                / WHEEL_SCALE).unsqueeze(-1)

    def mean_action(self, obs) -> torch.Tensor:
        raw = super(WheelCapMirrorModel, self).mean_action(obs)          # Phase10 mirror mean, uncapped
        cap = self.cap_for(obs).expand_as(raw)
        from xterra_loco.mjlab.rl.arch.phase_models.phase16b_model import soft_cap
        return soft_cap(raw, cap, self.wheel_mask, SOFT_BETA)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        if "walk_mix" not in sd:                   # a Phase16b donor: start at mix 0 (Phase16b's cap)
            sd["walk_mix"] = torch.zeros(())
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def as_jit(self) -> nn.Module:
        if not self.mirror_active:
            raise RuntimeError("WalkCapMirrorModel exports with the mirror installed only")
        return _ExportWalkCapModel(self)


class _ExportWalkCapModel(_ExportWheelCapModel):
    """Deployable mirror policy (own gait clock) with the speed-dependent wheel cap."""

    def __init__(self, model: WalkCapMirrorModel) -> None:
        super().__init__(model)
        self.walk_wheel: float = model.walk_wheel
        self.walk_v0: float = model.walk_v0
        self.walk_v1: float = model.walk_v1
        self.register_buffer("walk_mix", model.walk_mix.detach().clone().cpu())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ph = self.phase.expand(x.shape[0])
        clock = torch.stack((torch.sin(ph), torch.cos(ph)), dim=-1).to(x.dtype)
        a = self.branch(x, clock)
        x_m = x.index_select(-1, self.m_obs_idx) * self.m_obs_sgn
        clock_m = clock.index_select(-1, self.m_ph_idx) * self.m_ph_sgn
        b = self.branch(x_m, clock_m)
        out = 0.5 * (a + b.index_select(-1, self.m_act_idx) * self.m_act_sgn)
        cmd = x.index_select(-1, self.policy_idx).index_select(-1, self.cmd_cols)
        vx_abs = cmd[:, 0].abs()
        w_max = self.wheel_cap[3] * 5.0
        ramp = torch.clamp((vx_abs - self.walk_v0) / (self.walk_v1 - self.walk_v0), 0.0, 1.0)
        c = self.walk_wheel + (w_max - self.walk_wheel) * ramp
        cap = ((w_max + self.walk_mix * (c - w_max)) / 5.0).unsqueeze(-1).expand_as(out)
        sp = torch.nn.functional.softplus
        y = out - sp(self.beta * (out - cap)) / self.beta + sp(self.beta * (-cap - out)) / self.beta
        y = torch.maximum(torch.minimum(y, cap), -cap)
        out = self.wheel_mask * y + (1.0 - self.wheel_mask) * out
        vx = cmd[0, 0].abs()
        f = torch.clamp(self.f0 + self.fk * vx, self.f_min, self.f_max)
        self.phase.copy_(torch.remainder(self.phase + 2.0 * math.pi * f * self.dt, 2.0 * math.pi))
        return self.deterministic_output(out)


class WalkPPO(AdaptivePPO):
    """AdaptivePPO that tightens the walking wheel cap: walk_mix += 1 / walk_ramp_updates per update."""

    def __init__(self, actor, critic, storage, *, walk_ramp_updates: int = 800, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.walk_ramp_updates = max(1, int(walk_ramp_updates))

    def update(self) -> dict[str, float]:
        loss = super().update()
        m = self._raw_actor
        if hasattr(m, "set_walk_mix"):
            m.set_walk_mix(float(m.walk_mix) + 1.0 / self.walk_ramp_updates)
            loss["walk_mix"] = float(m.walk_mix)
        return loss
