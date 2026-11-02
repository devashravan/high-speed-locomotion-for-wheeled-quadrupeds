"""VPIES actor: dual-timescale history encoders + velocity estimator +
variational privileged scaffold, in front of the stock rsl-rl MLP head.

Paper equations implemented here (Ma et al., RA-L 2026):

* Eq. 11  ``h_short = f_S(o_{t-Ws+1:t})``            short encoder, MLP
* Eq. 12  ``h_long  = f_L(o_{t-Wl+1:t})``            per-frame MLP -> causal Conv1d stack -> linear
* Eq. 21  ``v_hat   = f_V(sg(h_long))``              velocity estimator (trained by VpiesPPO only)
* Eq. 13  ``a ~ pi([h_short, h_long, z, o_t, v_hat])``   training, ``z = mu + sigma * eps``
* Eq. 14  ``a ~ pi([h_short, h_long, 0, o_t, v_hat])``   deployment (``as_jit``)

Layer sizes follow Table I. Sizes the paper leaves open (``long_out_dim``,
the per-frame MLP in front of the convs) are cfg fields, recorded in
``agent.yaml``.

Observation layout: the actor group is TERM-MAJOR, oldest first (mjlab
flattens each term's history buffer and concatenates per term). It is
permuted once into frame-major ``(B, H, F)`` with a fixed gather index, so
the short and long windows are slices of the SAME buffer and can never drift
apart: ``o_t = H[:, -1]``, short = ``H[:, -Ws:]``, long = ``H[:, -Wl:]``.

Gradient routing (Algorithm 1):
  PPO surrogate/entropy -> head, f_S, f_L, scaffold (through z)
  beta * KL             -> scaffold          (added in VpiesPPO.update)
  L_vel                 -> f_V only          (h_long detached; v_hat detached into the head)
"""

from __future__ import annotations

import contextlib
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from rsl_rl.utils import resolve_nn_activation

# Extra key VpiesPPO adds to the observation TensorDict: the reparameterisation
# noise drawn at rollout time and reused in the update (Eq. 20 ratio).
SCAFFOLD_EPS_KEY = "scaffold_eps"
# Observation groups the env provides for training-only signals.
SCAFFOLD_OBS_GROUP = "scaffold"
VEL_TARGET_OBS_GROUP = "vel_target"

_LOG_STD_RANGE = (-6.0, 2.0)


def term_major_to_frame_major_index(term_dims: tuple[int, ...], history: int) -> torch.Tensor:
    """Gather index mapping a term-major flat vector to frame-major order.

    Term-major (mjlab): term t occupies ``[off_t, off_t + H*d_t)`` with its H
    frames contiguous, oldest first. Frame-major: frame h occupies
    ``[h*F, (h+1)*F)`` with the terms in order. ``x[:, idx].view(B, H, F)``.
    """
    frame = sum(term_dims)
    idx = torch.empty(history * frame, dtype=torch.long)
    term_off = 0  # offset of term t in the term-major vector
    cum = 0  # offset of term t inside one frame
    for d in term_dims:
        for h in range(history):
            src = term_off + h * d
            dst = h * frame + cum
            idx[dst : dst + d] = torch.arange(src, src + d)
        term_off += history * d
        cum += d
    return idx


class CausalConv1d(nn.Module):
    """Conv1d with ``k - 1`` left padding: output step i sees input steps <= i."""

    def __init__(self, channels: int, kernel: int, stride: int) -> None:
        super().__init__()
        self.pad = kernel - 1
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class LongEncoder(nn.Module):
    """f_L: per-frame MLP -> causal Conv1d stack -> flatten -> linear (Table I).

    Causal = left padding of ``k - 1`` per conv, so output step i only sees
    input steps <= i. With 50 steps and kernels (8, 5, 5) / strides (4, 1, 1)
    the time axis goes 50 -> 13 -> 13 -> 13.
    """

    def __init__(
        self,
        frame_dim: int,
        history: int,
        frame_hidden_dims: tuple[int, ...],
        channels: int,
        kernels: tuple[int, ...],
        strides: tuple[int, ...],
        out_dim: int,
        activation: str,
    ) -> None:
        super().__init__()
        if len(kernels) != len(strides):
            raise ValueError("long encoder: kernels and strides must have equal length")
        self.frame_mlp = MLP(frame_dim, channels, frame_hidden_dims, activation, last_activation=activation)
        self.convs = nn.ModuleList(CausalConv1d(channels, k, s) for k, s in zip(kernels, strides))
        self.act = resolve_nn_activation(activation)
        length = history
        for k, s in zip(kernels, strides):
            length = (length + (k - 1) - k) // s + 1
        self.out_len = length
        self.proj = nn.Linear(channels * length, out_dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """``seq``: (B, H, F) oldest -> newest. Returns (B, out_dim)."""
        x = self.frame_mlp(seq).transpose(1, 2)  # (B, C, H)
        for conv in self.convs:
            x = self.act(conv(x))
        return self.proj(x.flatten(1))


class VpiesActor(MLPModel):
    """rsl-rl actor model implementing Eq. 13 (training) and Eq. 14 (export)."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        term_dims: tuple[int, ...] = (3, 3, 3, 16, 16, 16, 3),
        history_long: int = 50,
        history_short: int = 5,
        short_hidden_dims: tuple[int, ...] = (128,),
        short_out_dim: int = 64,
        long_frame_hidden_dims: tuple[int, ...] = (64,),
        long_channels: int = 32,
        long_kernels: tuple[int, ...] = (8, 5, 5),
        long_strides: tuple[int, ...] = (4, 1, 1),
        long_out_dim: int = 64,
        est_hidden_dims: tuple[int, ...] = (128, 64, 32),
        use_scaffold: bool = True,
        latent_dim: int = 12,
        scaffold_trunk_hidden_dims: tuple[int, ...] = (128,),
        scaffold_feature_dim: int = 64,
        scaffold_head_hidden_dims: tuple[int, ...] = (32,),
        scaffold_obs_normalization: bool = True,
    ) -> None:
        if history_short > history_long:
            raise ValueError("history_short must be <= history_long")
        # Read by _get_latent_dim() inside MLPModel.__init__, so set first.
        self.frame_dim = int(sum(term_dims))
        self.short_out_dim = int(short_out_dim)
        self.long_out_dim = int(long_out_dim)
        self.latent_dim = int(latent_dim)
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg
        )
        if self.obs_dim != self.frame_dim * history_long:
            raise ValueError(
                f"actor obs width {self.obs_dim} != sum(term_dims) {self.frame_dim} x history_long "
                f"{history_long}; the env's actor history_length and term layout must match the model cfg."
            )
        self.term_dims = tuple(int(d) for d in term_dims)
        self.history_long = int(history_long)
        self.history_short = int(history_short)
        self.register_buffer("frame_index", term_major_to_frame_major_index(self.term_dims, self.history_long))

        # f_S, Table I [128, 64]
        self.short_encoder = MLP(self.history_short * self.frame_dim, self.short_out_dim, short_hidden_dims, activation)
        # f_L, Table I Conv1d (32 ch, k [8,5,5], s [4,1,1]) + linear projection
        self.long_encoder = LongEncoder(
            self.frame_dim,
            self.history_long,
            tuple(long_frame_hidden_dims),
            long_channels,
            tuple(long_kernels),
            tuple(long_strides),
            self.long_out_dim,
            activation,
        )
        # f_V, Table I [128, 64, 32] -> base linear velocity (3)
        self.velocity_estimator = MLP(self.long_out_dim, 3, est_hidden_dims, activation)

        # Scaffold q_phi(z | x), Table I: shared [128, 64], mu / sigma heads [32, 12]
        self.use_scaffold = bool(use_scaffold)
        self._deployment_latent = False
        if self.use_scaffold:
            if SCAFFOLD_OBS_GROUP not in obs.keys():
                raise ValueError(f"use_scaffold=True needs an '{SCAFFOLD_OBS_GROUP}' observation group from the env")
            x_dim = int(obs[SCAFFOLD_OBS_GROUP].shape[-1])
            self.scaffold_dim = x_dim
            self.scaffold_normalizer = (
                EmpiricalNormalization(x_dim) if scaffold_obs_normalization else nn.Identity()
            )
            self.scaffold_trunk = MLP(
                x_dim, scaffold_feature_dim, scaffold_trunk_hidden_dims, activation, last_activation=activation
            )
            self.scaffold_mu = MLP(scaffold_feature_dim, self.latent_dim, scaffold_head_hidden_dims, activation)
            self.scaffold_log_std = MLP(scaffold_feature_dim, self.latent_dim, scaffold_head_hidden_dims, activation)

    # ------------------------------------------------------------ layout
    def _get_latent_dim(self) -> int:
        return self.short_out_dim + self.long_out_dim + self.latent_dim + self.frame_dim + 3

    def frames(self, obs: TensorDict) -> torch.Tensor:
        """Actor history as (B, H, F), oldest first, after the actor normalizer."""
        x = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        x = self.obs_normalizer(x)
        return x.index_select(1, self.frame_index).view(x.shape[0], self.history_long, self.frame_dim)

    def encode(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(h_short, h_long) from a frame-major history."""
        h_short = self.short_encoder(seq[:, -self.history_short :].flatten(1))
        h_long = self.long_encoder(seq[:, -self.history_long :])
        return h_short, h_long

    # ---------------------------------------------------------- scaffold
    def scaffold_params(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        """(mu, log_sigma) of q_phi(z | x). Normalizer is NOT updated here."""
        feat = self.scaffold_trunk(self.scaffold_normalizer(obs[SCAFFOLD_OBS_GROUP]))
        log_std = self.scaffold_log_std(feat).clamp(*_LOG_STD_RANGE)
        return self.scaffold_mu(feat), log_std

    def scaffold_kl(self, obs: TensorDict) -> torch.Tensor:
        """Per-sample KL(q_phi(z|x) || N(0, I)), summed over latent dims. Shape (B,)."""
        if not self.use_scaffold:
            return torch.zeros(obs.batch_size[0], device=self.frame_index.device)
        mu, log_std = self.scaffold_params(obs)
        return 0.5 * (mu.square() + torch.exp(2.0 * log_std) - 1.0 - 2.0 * log_std).sum(dim=-1)

    def latent(self, obs: TensorDict, batch: int, device: torch.device) -> torch.Tensor:
        """z = mu + sigma * eps when the stored eps is present (training),
        else the prior mean 0 (inference, deployment, S-KL z^(p))."""
        if not self.use_scaffold or self._deployment_latent or SCAFFOLD_EPS_KEY not in obs.keys():
            return torch.zeros(batch, self.latent_dim, device=device)
        mu, log_std = self.scaffold_params(obs)
        return mu + torch.exp(log_std) * obs[SCAFFOLD_EPS_KEY]

    @contextlib.contextmanager
    def deployment_latent(self):
        """Force z = 0 (Eq. 14) for every forward inside the block."""
        prev = self._deployment_latent
        self._deployment_latent = True
        try:
            yield
        finally:
            self._deployment_latent = prev

    @torch.no_grad()
    def update_scaffold_normalization(self, x: torch.Tensor) -> None:
        """Called by VpiesPPO ONCE per iteration, after all minibatch updates,
        so a stored x_t maps to the same normalized input (hence the same z)
        throughout rollout collection and every PPO epoch."""
        if self.use_scaffold and isinstance(self.scaffold_normalizer, EmpiricalNormalization):
            self.scaffold_normalizer.update(x)

    # ----------------------------------------------------------- forward
    def estimate_velocity(self, obs: TensorDict) -> torch.Tensor:
        """f_V(sg(h_long)): gradient reaches f_V only (Eq. 21)."""
        with torch.no_grad():
            _, h_long = self.encode(self.frames(obs))
        return self.velocity_estimator(h_long)

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Eq. 13 input ``[h_short, h_long, z, o_t, v_hat]`` (Eq. 14 when z is forced to 0)."""
        seq = self.frames(obs)
        h_short, h_long = self.encode(seq)
        with torch.no_grad():
            v_hat = self.velocity_estimator(h_long)  # detached: PPO never trains f_V
        z = self.latent(obs, seq.shape[0], seq.device)
        return torch.cat([h_short, h_long, z, seq[:, -1], v_hat], dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        # Actor-obs normalizer only (stock behaviour). The scaffold normalizer
        # is deliberately NOT updated per env step; see update_scaffold_normalization.
        super().update_normalization(obs)

    # ------------------------------------------------------------ export
    def as_jit(self) -> nn.Module:
        return _JitVpiesActor(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        raise NotImplementedError("VPIES export is TorchScript only (as_jit); see scripts/sim2sim_mujoco_dhav1w.py")


class _JitVpiesActor(nn.Module):
    """Deployment policy, Eq. 14: scaffold removed, z = 0. Input: the flat
    term-major actor vector (B, Wl*F) exactly as deploy.yaml describes it."""

    def __init__(self, m: VpiesActor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(m.obs_normalizer)
        self.short_encoder = copy.deepcopy(m.short_encoder)
        self.long_encoder = copy.deepcopy(m.long_encoder)
        self.velocity_estimator = copy.deepcopy(m.velocity_estimator)
        self.mlp = copy.deepcopy(m.mlp)
        self.deterministic_output = m.distribution.as_deterministic_output_module()
        self.register_buffer("frame_index", m.frame_index.clone())
        self.register_buffer("zero_latent", torch.zeros(1, m.latent_dim))
        self.history_long = m.history_long
        self.history_short = m.history_short
        self.frame_dim = m.frame_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        b = x.shape[0]
        seq = x.index_select(1, self.frame_index).view(b, self.history_long, self.frame_dim)
        h_short = self.short_encoder(seq[:, seq.shape[1] - self.history_short :].flatten(1))
        h_long = self.long_encoder(seq)
        v_hat = self.velocity_estimator(h_long)
        z = self.zero_latent.expand(b, -1)
        out = self.mlp(torch.cat([h_short, h_long, z, seq[:, -1], v_hat], dim=-1))
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        pass
