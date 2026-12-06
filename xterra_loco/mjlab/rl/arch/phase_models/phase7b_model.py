"""Phase7b model: Phase7's AdaptiveModel + the gait clock as a policy input.

Head input = ``[newest 6 frames (360), v_hat (3), z_hat (32), sin phi, cos phi]``.
In training phi comes from the ``gait_phase`` obs group (the env's per-env clock,
``mdp/phase7b.py``). The exported TorchScript keeps its own clock, so the deploy
contract is unchanged (flat 60 x 24 actor vector in, 16 actions out)::

    call k:  out = policy(x_k, phi_k);   phi_{k+1} = phi_k + 2 pi f(vx_cmd(x_k)) dt

which is exactly the env's update (advanced with the command the policy just
saw, reset to 0 at episode start). ``reset()`` sets phi = 0; call it at the
start of each episode if the runtime supports it. The clock is free-running,
so a policy that is never reset still works with an arbitrary start phase.

Warm start: a Phase7 / Phase4-6 student donor loads with the two phase columns
of the head's first layer at zero, i.e. it starts as the donor policy.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import HiddenState

from xterra_loco.mjlab.rl.arch.phase_models.estimator import WHEEL_ACTION_COLS, WHEEL_SIDE
from xterra_loco.mjlab.rl.arch.phase_models.phase7_adaptive import AdaptiveModel
from xterra_loco.mjlab.rl.arch.phase_models.mdp_phase7b import GAIT_F0, GAIT_F_MAX, GAIT_F_MIN, GAIT_K

PHASE_DIM = 2


class PhaseAdaptiveModel(AdaptiveModel):
    def __init__(self, obs: TensorDict, obs_groups, obs_set, output_dim, *,
                 phase_group: str = "gait_phase", policy_dt: float = 0.02,
                 gait_freq: tuple[float, float, float, float] | None = None, **kwargs) -> None:
        self.phase_group = phase_group
        # (f0, k, f_min, f_max): clock frequency f = clip(f0 + k |vx_cmd|, f_min, f_max) [Hz]
        self.gait_freq = tuple(float(v) for v in (gait_freq or (GAIT_F0, GAIT_K, GAIT_F_MIN, GAIT_F_MAX)))
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        if phase_group not in obs.keys():
            raise KeyError(f"PhaseAdaptiveModel: obs group {phase_group!r} is not produced by the env")
        if int(obs[phase_group].shape[-1]) != PHASE_DIM:
            raise ValueError(f"{phase_group} must be [sin, cos]")
        self.policy_dt = float(policy_dt)

    def _get_latent_dim(self) -> int:
        return super()._get_latent_dim() + PHASE_DIM

    def get_latent(self, obs: TensorDict, masks: torch.Tensor | None = None,
                   hidden_state: HiddenState = None) -> torch.Tensor:
        base = super().get_latent(obs, masks, hidden_state)
        return torch.cat((base, obs[self.phase_group]), dim=-1)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        w = sd.get("mlp.0.weight")
        want = self.mlp[0].weight.shape[1]
        if w is not None and w.shape[1] == want - PHASE_DIM:
            sd["mlp.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], PHASE_DIM)], dim=1)
            print(f"[INFO] PhaseAdaptiveModel: {w.shape[1]}-wide donor head; the 2 phase columns start at zero")
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def as_jit(self) -> nn.Module:
        return _ExportPhaseModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return self.as_jit()


class _ExportPhaseModel(nn.Module):
    """Deterministic deployable policy with its own gait clock (TorchScript)."""

    is_recurrent: bool = False

    def __init__(self, model: PhaseAdaptiveModel) -> None:
        super().__init__()
        self.mlp = copy.deepcopy(model.mlp)
        self.estimator = copy.deepcopy(model.estimator)
        self.history_encoder = copy.deepcopy(model.history_encoder)
        self.register_buffer("policy_idx", model.policy_idx.detach().clone().cpu())
        self.register_buffer("estimator_idx", model.estimator_idx.detach().clone().cpu())
        self.register_buffer("frame_idx", model.frame_idx.detach().clone().cpu())
        self.history: int = int(model.history)
        self.enc_channels: int = int(model.enc_channels)
        self.input_size: int = int(model.obs_dim)
        out_dim = int(model.mlp[-1].out_features)
        self.has_ff: bool = model.wheel_ff is not None
        ff_w = torch.zeros(out_dim, 2)
        if model.wheel_ff is not None:
            ff = model.wheel_ff
            k = 1.0 / (float(ff["radius"]) * float(ff["scale"]))
            for col, side in zip(WHEEL_ACTION_COLS, WHEEL_SIDE):
                ff_w[col, 0] = k
                ff_w[col, 1] = side * float(ff["half_track"]) * k
        self.register_buffer("ff_weight", ff_w)
        self.register_buffer("cmd_cols", torch.tensor(list(model._cmd_cols), dtype=torch.long))
        self.register_buffer("ff_alpha", torch.tensor(float(model.ff_alpha)))
        self.register_buffer("phase", torch.zeros(1))
        self.dt: float = float(model.policy_dt)
        self.f0, self.fk, self.f_min, self.f_max = (float(v) for v in model.gait_freq)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = x.index_select(-1, self.policy_idx)
        v_hat = self.estimator(p.index_select(-1, self.estimator_idx))
        h = x.index_select(-1, self.frame_idx).reshape(-1, self.history, self.enc_channels).transpose(1, 2)
        z = self.history_encoder(h)
        ph = self.phase.expand(x.shape[0])
        clock = torch.stack((torch.sin(ph), torch.cos(ph)), dim=-1).to(x.dtype)
        out = self.mlp(torch.cat((p, v_hat, z, clock), dim=-1))
        cmd = p.index_select(-1, self.cmd_cols)
        if self.has_ff:
            out = out + self.ff_alpha * torch.matmul(cmd, self.ff_weight.t())
        # advance the clock with the command just observed (batch row 0)
        vx = cmd[0, 0].abs()
        f = torch.clamp(self.f0 + self.fk * vx, self.f_min, self.f_max)
        self.phase.copy_(torch.remainder(self.phase + 2.0 * math.pi * f * self.dt, 2.0 * math.pi))
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        self.phase.zero_()

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
