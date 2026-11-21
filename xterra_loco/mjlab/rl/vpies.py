"""VPIES actor without the privileged scaffold: dual-timescale history
encoders + velocity estimator in front of the stock rsl-rl MLP head.

From Ma et al., RA-L 2026, with the variational scaffold (z) removed:

* Eq. 11  ``h_short = f_S(o_{t-Ws+1:t})``      short encoder, MLP
* Eq. 12  ``h_long  = f_L(o_{t-Wl+1:t})``      per-frame MLP -> causal Conv1d stack -> linear
* Eq. 21  ``v_hat   = f_V(sg(h_long))``        velocity estimator (trained by VpiesPPO only)
* policy  ``a ~ pi([h_short, h_long, o_t, v_hat])``   same in training and deployment

Layer sizes follow Table I. Sizes the paper leaves open (``long_out_dim``,
the per-frame MLP in front of the convs) are cfg fields, recorded in
``agent.yaml``.

Observation layout: the actor group is TERM-MAJOR, oldest first (mjlab
flattens each term's history buffer and concatenates per term). It is
permuted once into frame-major ``(B, H, F)`` with a fixed gather index, so
the short and long windows are slices of the SAME buffer and can never drift
apart: ``o_t = H[:, -1]``, short = ``H[:, -Ws:]``, long = ``H[:, -Wl:]``.

Gradient routing:
  PPO surrogate/entropy -> head, f_S, f_L
  L_vel                 -> f_V only   (h_long detached; v_hat detached into the head)

Optional left/right mirror symmetry (``mirror``, soumil's Phase3 stage 4): the
mean action is made exactly equivariant under the robot's x-z mirror,

    mu(s) = 0.5 * [ f(s) + M_a f(M_s s) ]

with f the whole actor above and M_s / M_a the maps of
``velocity_estimator.mirror_maps`` (left and right legs swapped, hip sign
flipped; vy, wz, gyro roll and yaw, gravity y and pose roll flipped). Then
mu(M_s s) = M_a mu(s) for any weights, so the policy cannot carry a built-in
turn on a straight command. f_V is also trained on the mirrored history with
the mirrored target (vy flipped). The maps are buffers that are not saved, so
a checkpoint loads with or without ``mirror``; the mirror point is the zero
vector, so it needs ``obs_normalization=False``.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, HiddenState
from rsl_rl.utils import resolve_nn_activation, unpad_trajectories

from .velocity_estimator import ACTOR_TERMS, mirror_maps

# Observation group the env provides for the estimator target (training only).
VEL_TARGET_OBS_GROUP = "vel_target"
# Mirrored body velocity (vx, vy, vz): vy flips.
VEL_TARGET_MIRROR_SIGN = (1.0, -1.0, 1.0)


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
    """rsl-rl actor model: ``a ~ pi([h_short, h_long, o_t, v_hat])``."""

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
        mirror: bool = False,
    ) -> None:
        if history_short > history_long:
            raise ValueError("history_short must be <= history_long")
        # Read by _get_latent_dim() inside MLPModel.__init__, so set first.
        self.frame_dim = int(sum(term_dims))
        self.short_out_dim = int(short_out_dim)
        self.long_out_dim = int(long_out_dim)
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

        self.mirror = bool(mirror)
        if self.mirror:
            if obs_normalization:
                raise ValueError("mirror=True needs obs_normalization=False (the mirror point must be 0)")
            if self.term_dims != tuple(d for _, d in ACTOR_TERMS):
                raise ValueError(
                    f"mirror=True needs the dhav1w actor layout {list(ACTOR_TERMS)}; got term_dims {self.term_dims}"
                )
            oi, os_, ai, as_ = mirror_maps(self.obs_dim)
            self.register_buffer("mirror_obs_idx", oi, persistent=False)
            self.register_buffer("mirror_obs_sgn", os_, persistent=False)
            self.register_buffer("mirror_act_idx", ai, persistent=False)
            self.register_buffer("mirror_act_sgn", as_, persistent=False)
            self.register_buffer("mirror_vel_sgn", torch.tensor(VEL_TARGET_MIRROR_SIGN), persistent=False)

    # ------------------------------------------------------------ layout
    def _get_latent_dim(self) -> int:
        return self.short_out_dim + self.long_out_dim + self.frame_dim + 3

    def frames(self, obs: TensorDict, mirrored: bool = False) -> torch.Tensor:
        """Actor history as (B, H, F), oldest first, after the actor normalizer."""
        x = self._actor_input(obs)
        if mirrored:
            x = self.mirror_obs(x)
        return self._frames_flat(x)

    def _actor_input(self, obs: TensorDict) -> torch.Tensor:
        """Flat term-major actor vector, before the mirror (a subclass may offset it)."""
        return torch.cat([obs[g] for g in self.obs_groups], dim=-1)

    def _frames_flat(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        return x.index_select(1, self.frame_index).view(x.shape[0], self.history_long, self.frame_dim)

    def mirror_obs(self, x: torch.Tensor) -> torch.Tensor:
        """M_s on the flat term-major actor vector."""
        return x.index_select(-1, self.mirror_obs_idx) * self.mirror_obs_sgn

    def encode(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(h_short, h_long) from a frame-major history."""
        h_short = self.short_encoder(seq[:, -self.history_short :].flatten(1))
        h_long = self.long_encoder(seq[:, -self.history_long :])
        return h_short, h_long

    # ----------------------------------------------------------- forward
    def estimate_velocity(self, obs: TensorDict, mirrored: bool = False) -> torch.Tensor:
        """f_V(sg(h_long)): gradient reaches f_V only (Eq. 21). ``mirrored``
        estimates from M_s of the history (the mirror branch's input)."""
        with torch.no_grad():
            _, h_long = self.encode(self.frames(obs, mirrored))
        return self.velocity_estimator(h_long)

    def _mirror_combine(self, x: torch.Tensor, f_s: torch.Tensor, f_ms: torch.Tensor) -> torch.Tensor:
        """``0.5 * [f(s) + M_a f(M_s s)]`` from f(s) and f(M_s s); ``x`` (the
        flat actor input) is for subclasses that weight the two by state."""
        return 0.5 * (f_s + f_ms.index_select(-1, self.mirror_act_idx) * self.mirror_act_sgn)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        # MLPModel.forward with, under ``mirror``, the mean made left/right
        # equivariant (one batched pass over s and M_s s).
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        x = self._actor_input(obs)
        if self.mirror:
            n = x.shape[0]
            both = self._mean(torch.cat([x, self.mirror_obs(x)], dim=0))
            mlp_output = self._mirror_combine(x, both[:n], both[n:])
        else:
            mlp_output = self._mean(x)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        """Head output for flat actor vectors (no mirror)."""
        seq = self._frames_flat(x)
        h_short, h_long = self.encode(seq)
        with torch.no_grad():
            v_hat = self.velocity_estimator(h_long)  # detached: PPO never trains f_V
        return self.mlp(torch.cat([h_short, h_long, seq[:, -1], v_hat], dim=-1))

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Policy-head input ``[h_short, h_long, o_t, v_hat]``."""
        seq = self.frames(obs)
        h_short, h_long = self.encode(seq)
        with torch.no_grad():
            v_hat = self.velocity_estimator(h_long)  # detached: PPO never trains f_V
        return torch.cat([h_short, h_long, seq[:, -1], v_hat], dim=-1)

    # ------------------------------------------------------------ export
    def as_jit(self) -> nn.Module:
        return _JitVpiesActor(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        raise NotImplementedError("VPIES export is TorchScript only (as_jit); see scripts/sim2sim_mujoco_dhav1w.py")


class _JitVpiesActor(nn.Module):
    """Deployment policy. Input: the flat term-major actor vector (B, Wl*F)
    exactly as deploy.yaml describes it."""

    def __init__(self, m: VpiesActor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(m.obs_normalizer)
        self.short_encoder = copy.deepcopy(m.short_encoder)
        self.long_encoder = copy.deepcopy(m.long_encoder)
        self.velocity_estimator = copy.deepcopy(m.velocity_estimator)
        self.mlp = copy.deepcopy(m.mlp)
        self.deterministic_output = m.distribution.as_deterministic_output_module()
        self.register_buffer("frame_index", m.frame_index.clone())
        self.history_long = m.history_long
        self.history_short = m.history_short
        self.frame_dim = m.frame_dim
        # TorchScript needs every attribute, so the buffers exist even with the
        # mirror off (empty then); ``has_mirror`` selects the path.
        self.has_mirror: bool = bool(getattr(m, "mirror", False))
        if self.has_mirror:
            oi, os_, ai, as_ = m.mirror_obs_idx, m.mirror_obs_sgn, m.mirror_act_idx, m.mirror_act_sgn
        else:
            oi = ai = torch.zeros(0, dtype=torch.long)
            os_ = as_ = torch.zeros(0)
        self.register_buffer("mirror_obs_idx", oi.clone())
        self.register_buffer("mirror_obs_sgn", os_.clone())
        self.register_buffer("mirror_act_idx", ai.clone())
        self.register_buffer("mirror_act_sgn", as_.clone())

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        b = x.shape[0]
        seq = x.index_select(1, self.frame_index).view(b, self.history_long, self.frame_dim)
        h_short = self.short_encoder(seq[:, seq.shape[1] - self.history_short :].flatten(1))
        h_long = self.long_encoder(seq)
        v_hat = self.velocity_estimator(h_long)
        return self.mlp(torch.cat([h_short, h_long, seq[:, -1], v_hat], dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_mirror:
            n = x.shape[0]
            x_m = x.index_select(1, self.mirror_obs_idx) * self.mirror_obs_sgn
            both = self._mean(torch.cat([x, x_m], dim=0))
            out = 0.5 * (both[:n] + both[n:].index_select(1, self.mirror_act_idx) * self.mirror_act_sgn)
        else:
            out = self._mean(x)
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        pass
