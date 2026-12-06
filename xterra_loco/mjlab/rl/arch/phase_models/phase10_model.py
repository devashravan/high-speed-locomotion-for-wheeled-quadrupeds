"""Phase10 model: Phase8's actor made exactly left/right mirror-equivariant.

member A's Phase3 result (``phase3_changes.md``, "a mirror-symmetric actor"): a
policy trained with mirror AUGMENTATION is only approximately symmetric, and the
remaining bias is a steady yaw moment (P8 ``model_4400``: 42-78 deg of heading
change over a 100 m dash). Making the mean action equivariant by construction
removes it for any weights::

    mu(s) = 1/2 * [ f(s) + M_a f(M_s s) ]

``f`` is the whole Phase8 actor (velocity estimator, history encoder, head,
wheel feed-forward). ``M_s`` mirrors the actor observation, ``M_a`` the 16
actions; both are signed permutations and their own inverse, so
``mu(M_s s) = M_a mu(s)``. The TROT clock mirrors as ``[sin, cos] -> [-sin, -cos]``
(a mirrored trot is the same trot half a cycle later), so the gait stays a trot.

The maps are signed permutations taken from the env's own mirror
(``rl/symmetry.py``) by :func:`mirror_maps_from_env`; ``Phase10Runner`` installs
them. Until then the model is the plain Phase8 actor. A Phase8 checkpoint loads
unchanged (the maps are not learned).

The exported TorchScript carries the mirror (two passes per call), so the deploy
contract is unchanged: flat 60 x 24 actor vector in, 16 actions out.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import HiddenState
from rsl_rl.utils import unpad_trajectories

from xterra_loco.mjlab.rl.arch.phase_models.estimator import _wheel_ff_add
from xterra_loco.mjlab.rl.arch.phase_models.phase7b_model import PhaseAdaptiveModel, _ExportPhaseModel
from xterra_loco.mjlab.rl.arch.phase_models.symmetry import JOINT_PERM, JOINT_SIGN


def mirror_maps_from_env(env, groups) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``{group: (index, sign)}`` with ``mirrored = x[..., index] * sign``, read off the env's mirror."""
    from xterra_loco.mjlab.rl.arch.phase_models.symmetry import _mirrors

    mirrors = _mirrors(env)
    out = {}
    for g in groups:
        m = mirrors[g]
        probe = torch.arange(1, m.width + 1, dtype=torch.float64).unsqueeze(0)
        y = m(probe)[0]
        idx = (y.abs().round().long() - 1)
        sgn = torch.sign(y).float()
        if sorted(idx.tolist()) != list(range(m.width)):
            raise ValueError(f"mirror of obs group {g!r} is not a signed permutation")
        out[g] = (idx, sgn)
    return out


class MirrorPhaseAdaptiveModel(PhaseAdaptiveModel):
    def __init__(self, obs: TensorDict, obs_groups, obs_set, output_dim, *, mirror: bool = True, **kwargs) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.mirror = bool(mirror)
        self._mirror_groups = list(self.obs_groups) + [self.phase_group, self.estimator_target_group]
        for g in self._mirror_groups:
            w = int(obs[g].shape[-1])
            self.register_buffer(f"mirror_idx_{g}", torch.arange(w, dtype=torch.long))
            self.register_buffer(f"mirror_sgn_{g}", torch.ones(w))
        self.register_buffer("mirror_act_idx", JOINT_PERM.clone())
        self.register_buffer("mirror_act_sgn", JOINT_SIGN.clone())
        self.register_buffer("mirror_ready", torch.zeros(()))

    # ------------------------------------------------------------------ maps
    def set_mirror_maps(self, maps: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
        for g in self._mirror_groups:
            idx, sgn = maps[g]
            getattr(self, f"mirror_idx_{g}").copy_(idx.to(self.mirror_act_idx.device))
            getattr(self, f"mirror_sgn_{g}").copy_(sgn.to(self.mirror_act_sgn.device))
        self.mirror_ready.fill_(1.0)

    @property
    def mirror_active(self) -> bool:
        return self.mirror and bool(self.mirror_ready > 0)

    def _mirror_group(self, g: str, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(-1, getattr(self, f"mirror_idx_{g}")) * getattr(self, f"mirror_sgn_{g}")

    def mirror_actions(self, a: torch.Tensor) -> torch.Tensor:
        return a.index_select(-1, self.mirror_act_idx) * self.mirror_act_sgn

    def _inputs(self, obs, mirrored: bool) -> dict[str, torch.Tensor]:
        groups = list(self.obs_groups) + [self.phase_group]
        if not mirrored:
            return {g: obs[g] for g in groups}
        return {g: self._mirror_group(g, obs[g]) for g in groups}

    # --------------------------------------------------------------- forward
    def _mean(self, obs) -> torch.Tensor:
        out = self.mlp(self.get_latent(obs))
        if self.wheel_ff is not None:
            p = self.policy_obs(self.actor_obs(obs))
            out = out + _wheel_ff_add(p, self.mlp[-1].out_features, self.wheel_ff, self.wheel_ff_alpha,
                                      self._cmd_cols)
        return out

    def mean_action(self, obs) -> torch.Tensor:
        if not self.mirror_active:
            return self._mean(obs)
        a, b = self._inputs(obs, False), self._inputs(obs, True)
        n = a[self.phase_group].shape[0]
        both = self._mean({g: torch.cat((a[g], b[g]), dim=0) for g in a})
        return 0.5 * (both[:n] + self.mirror_actions(both[n:]))

    def forward(self, obs: TensorDict, masks: torch.Tensor | None = None,
                hidden_state: HiddenState = None, stochastic_output: bool = False) -> torch.Tensor:
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        mean = self.mean_action(obs)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mean)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mean)
        return mean

    def estimator_loss(self, obs: TensorDict) -> torch.Tensor:
        loss = super().estimator_loss(obs)
        if not self.mirror_active:
            return loss
        # the mirrored branch feeds the estimator mirrored histories: train it on those too
        tg = self.estimator_target_group
        actor_m = torch.cat([self._mirror_group(g, obs[g]) for g in self.obs_groups], dim=-1)
        loss_m = nn.functional.mse_loss(self.estimate(actor_m), self._mirror_group(tg, obs[tg]))
        return 0.5 * (loss + loss_m)

    # --------------------------------------------------------------- loading
    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        own = self.state_dict()
        for k in own:
            if k.startswith("mirror_") and k not in sd:      # Phase8 donor: keep this model's maps
                sd[k] = own[k].detach().clone()
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def as_jit(self) -> nn.Module:
        return _ExportMirrorPhaseModel(self) if self.mirror_active else _ExportPhaseModel(self)


class _ExportMirrorPhaseModel(_ExportPhaseModel):
    """Deployable policy with its own gait clock and the left/right mirror (TorchScript)."""

    def __init__(self, model: MirrorPhaseAdaptiveModel) -> None:
        super().__init__(model)
        idx, sgn, off = [], [], 0
        for g in model.obs_groups:
            i = getattr(model, f"mirror_idx_{g}").detach().cpu()
            idx.append(i + off)
            sgn.append(getattr(model, f"mirror_sgn_{g}").detach().cpu())
            off += int(i.numel())
        self.register_buffer("m_obs_idx", torch.cat(idx))
        self.register_buffer("m_obs_sgn", torch.cat(sgn))
        pg = model.phase_group
        self.register_buffer("m_ph_idx", getattr(model, f"mirror_idx_{pg}").detach().clone().cpu())
        self.register_buffer("m_ph_sgn", getattr(model, f"mirror_sgn_{pg}").detach().clone().cpu())
        self.register_buffer("m_act_idx", model.mirror_act_idx.detach().clone().cpu())
        self.register_buffer("m_act_sgn", model.mirror_act_sgn.detach().clone().cpu())

    def branch(self, x: torch.Tensor, clock: torch.Tensor) -> torch.Tensor:
        p = x.index_select(-1, self.policy_idx)
        v_hat = self.estimator(p.index_select(-1, self.estimator_idx))
        h = x.index_select(-1, self.frame_idx).reshape(-1, self.history, self.enc_channels).transpose(1, 2)
        z = self.history_encoder(h)
        out = self.mlp(torch.cat((p, v_hat, z, clock), dim=-1))
        if self.has_ff:
            cmd = p.index_select(-1, self.cmd_cols)
            out = out + self.ff_alpha * torch.matmul(cmd, self.ff_weight.t())
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ph = self.phase.expand(x.shape[0])
        clock = torch.stack((torch.sin(ph), torch.cos(ph)), dim=-1).to(x.dtype)
        a = self.branch(x, clock)
        x_m = x.index_select(-1, self.m_obs_idx) * self.m_obs_sgn
        clock_m = clock.index_select(-1, self.m_ph_idx) * self.m_ph_sgn
        b = self.branch(x_m, clock_m)
        out = 0.5 * (a + b.index_select(-1, self.m_act_idx) * self.m_act_sgn)
        # advance the clock with the command just observed (batch row 0)
        vx = x.index_select(-1, self.policy_idx).index_select(-1, self.cmd_cols)[0, 0].abs()
        f = torch.clamp(self.f0 + self.fk * vx, self.f_min, self.f_max)
        self.phase.copy_(torch.remainder(self.phase + 2.0 * math.pi * f * self.dt, 2.0 * math.pi))
        return self.deterministic_output(out)
