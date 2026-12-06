"""Mixture-of-Experts actor (He et al., Front. Robot. AI 13:1788395, 2026).

The actor's mean head is a gate plus N full-action experts; the critic, the
Gaussian action distribution and the actor observation contract are the
stock ones.

* Eq. 9   ``g = softmax(G(s))``           gate MLP ``G`` (paper: "[128, 64]")
* Eq. 10  ``K = top-k(g)``                 k = 1 in the paper
* Eq. 11  ``mu = sum_{i in K} w_i E_i(s)`` w = g renormalised over K
* Eq. 8   load-balancing loss on the batch-mean g (``moe_aux_loss``; added to
          the PPO loss by ``moe_ppo.MoePPO``)

Gate and experts read the SAME input: the actor obs group, i.e. the deployed
proprioceptive history (no critic or privileged group can reach them; the
model refuses any obs set other than ``"actor"``).

``routing`` selects how the gate is trained (MOE_PHASE0_AUDIT.md section 1.1):

* ``"sparse"``     paper-literal. With k = 1 the renormalised weight is the
                   constant 1, so mu = E_{i*}(s) and the PPO loss sends NO
                   gradient to the gate; only the load-balancing loss trains it.
* ``"sparse_st"``  same forward values (top-k), but the gate gets the dense
                   gradient through a straight-through estimator
                   ``w + g - stopgrad(g)``. Not in the paper; ours.
* ``"dense"``      mu = sum_i g_i E_i(s) (soft mixture; an ablation).

Optional concurrent velocity estimator (``estimator_hidden_dims``; the
estimator of ``velocity_estimator.py``, Zhou et al. IROS 2025): an MLP reads the
actor history WITHOUT the command terms and regresses the body-frame linear
velocity; the DETACHED estimate is appended to the input of the gate and of
every expert, ``x = [s, v_hat(s)]``. It is trained only by its own MSE loss
against the ``estimator_target`` obs group (``MoePPO``), so PPO never pulls it
off the true velocity. At deployment it reads the same 360-d actor vector.

Optional gait-phase estimator (``phase_hidden_dims``): a second MLP on the same
command-free history regresses each leg's wheel contact and time since its
last touchdown (``PHASE_OUTPUT_DIM`` = 8, ``mdp.gait_phase_target``); its
DETACHED estimate is appended after ``v_hat``, ``x = [s, v_hat, phase_hat]``.
It is trained only by its own MSE loss against the ``phase_target`` obs group
(``MoePPO``), so the actor learns where each leg is in its stride without a
clock input: the deployed input is still the actor vector alone.

The policy is ``N(mu(s), sigma)`` with one shared, state-independent std
(``GaussianDistribution``, unchanged). Routing is a deterministic function of
the observation, so ``log_prob`` / ``entropy`` / ``kl`` of the stock
distribution are exact for it. Every expert is evaluated every step (sparse
routing, dense compute); unselected experts get zero weight and so zero
gradient.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP

from .velocity_estimator import ESTIMATOR_OUTPUT_DIM, actor_layout

ROUTINGS = ("sparse", "sparse_st", "dense")
PHASE_OUTPUT_DIM = 8  # per leg FL, FR, RL, RR: contact, then time since touchdown (mdp.gait_phase_target)


def moe_aux_loss(mean_probs: torch.Tensor) -> torch.Tensor:
    """Eq. 8: ``sum_i w_i ln w_i + 0.5 * (1/N) * sum_i |w_i - 1/N|``.

    ``mean_probs`` [N]: the batch-mean gate probability of each expert. Both
    terms are minimised by uniform AVERAGE usage (value ``-ln N``); per-sample
    routing may stay peaked. Gradients reach the gate only.
    """
    n = mean_probs.shape[-1]
    w = mean_probs.clamp_min(1e-12)
    neg_entropy = torch.sum(w * torch.log(w), dim=-1)
    mad = torch.sum(torch.abs(mean_probs - 1.0 / n), dim=-1) / n
    return neg_entropy + 0.5 * mad


def routing_weights(probs: torch.Tensor, top_k: int, routing: str) -> torch.Tensor:
    """Per-expert mixing weights [B, N] for gate probabilities ``probs`` [B, N]."""
    if routing == "dense":
        return probs
    top_vals, top_idx = torch.topk(probs, top_k, dim=-1)
    if routing == "sparse" and top_k == 1:
        # The renormalised weight is exactly 1. Build it as a constant: v / v
        # has the same value but leaves a ~1e-7 rounding gradient on the gate
        # that Adam (eps 1e-8) would amplify into real updates.
        return torch.zeros_like(probs).scatter(-1, top_idx, 1.0)
    kept = torch.zeros_like(probs).scatter(-1, top_idx, top_vals)
    w = kept / kept.sum(dim=-1, keepdim=True)
    if routing == "sparse_st":
        # Forward value = w; backward = d(probs) (straight-through).
        w = w.detach() + probs - probs.detach()
    return w


class MoeMeanHead(nn.Module):
    """Gate + experts: ``x [B, D] -> mu [B, out_dim]``."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_experts: int,
        expert_hidden_dims: tuple[int, ...],
        activation: str,
        gate_hidden_dims: tuple[int, ...],
        gate_activation: str,
        top_k: int,
        routing: str,
    ) -> None:
        super().__init__()
        if routing not in ROUTINGS:
            raise ValueError(f"routing {routing!r} not in {ROUTINGS}")
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k={top_k} must be in [1, num_experts={num_experts}]")
        if num_experts < 2:
            raise ValueError("a mixture needs num_experts >= 2")
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.routing = routing
        self.gate = MLP(in_dim, num_experts, tuple(gate_hidden_dims), gate_activation)
        self.experts = nn.ModuleList(
            MLP(in_dim, out_dim, tuple(expert_hidden_dims), activation) for _ in range(num_experts)
        )

    def gate_probs(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.gate(x), dim=-1)

    def expert_outputs(self, x: torch.Tensor) -> torch.Tensor:
        """All experts' outputs [B, N, out_dim]."""
        return torch.stack([e(x) for e in self.experts], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = routing_weights(self.gate_probs(x), self.top_k, self.routing)
        return torch.sum(w.unsqueeze(-1) * self.expert_outputs(x), dim=1)


class MoeActor(MLPModel):
    """rsl-rl actor whose mean head is :class:`MoeMeanHead`.

    ``hidden_dims`` / ``activation`` are each expert's (the stock actor's
    widths), so one expert is architecturally the single-MLP actor.
    ``speed_obs_index`` (optional) is the column of the flat actor vector
    holding the newest commanded forward speed; ``MoePPO`` uses it only to log
    routing per speed band. ``estimator_hidden_dims`` (optional) adds the
    concurrent velocity estimator; gate and experts then read ``[s, v_hat]``.
    """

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
        num_experts: int = 2,
        top_k: int = 1,
        routing: str = "sparse",
        gate_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        gate_activation: str = "elu",
        speed_obs_index: int | None = None,
        estimator_hidden_dims: tuple[int, ...] | list[int] | None = None,
        estimator_activation: str = "elu",
        estimator_target_group: str = "estimator_target",
        phase_hidden_dims: tuple[int, ...] | list[int] | None = None,
        phase_activation: str = "elu",
        phase_target_group: str = "phase_target",
    ) -> None:
        if obs_set != "actor":
            raise ValueError(f"MoeActor is an actor only (obs_set={obs_set!r})")
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg
        )
        head_out = self.distribution.input_dim if self.distribution is not None else output_dim
        # Concurrent velocity / gait-phase estimators on the command-free actor history.
        self.estimator_target_group = estimator_target_group
        self.phase_target_group = phase_target_group
        head_in = self.obs_dim
        if estimator_hidden_dims is not None or phase_hidden_dims is not None:
            slices, _ = actor_layout(self.obs_dim)
            cols = [c for a, b in slices for c in range(a, b)]
            self.register_buffer("estimator_cols", torch.tensor(cols, dtype=torch.long), persistent=False)
        if estimator_hidden_dims is not None:
            self.estimator: nn.Module | None = MLP(
                len(cols), ESTIMATOR_OUTPUT_DIM, tuple(estimator_hidden_dims), estimator_activation
            )
            head_in += ESTIMATOR_OUTPUT_DIM
        else:
            self.estimator = None
        if phase_hidden_dims is not None:
            self.phase_estimator: nn.Module | None = MLP(
                len(cols), PHASE_OUTPUT_DIM, tuple(phase_hidden_dims), phase_activation
            )
            head_in += PHASE_OUTPUT_DIM
        else:
            self.phase_estimator = None
        # Replace the stock single MLP with the mixture.
        self.mlp = MoeMeanHead(
            head_in,
            head_out,
            num_experts,
            tuple(hidden_dims),
            activation,
            tuple(gate_hidden_dims),
            gate_activation,
            top_k,
            routing,
        )
        if self.distribution is not None:
            for expert in self.mlp.experts:
                self.distribution.init_mlp_weights(expert)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.routing = routing
        self.speed_obs_index = None if speed_obs_index is None else int(speed_obs_index)

    # ---------------------------------------------------------- estimator
    def estimate(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """Body-frame (vx, vy, vz) estimate from the flat actor vector (with grad)."""
        return self.estimator(actor_obs.index_select(-1, self.estimator_cols))

    def estimator_loss(self, obs: TensorDict) -> torch.Tensor:
        x = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        return nn.functional.mse_loss(self.estimate(x), obs[self.estimator_target_group])

    def estimate_phase(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """Per-leg (contact, time since touchdown) estimate [B, 8] (with grad)."""
        return self.phase_estimator(actor_obs.index_select(-1, self.estimator_cols))

    def phase_loss(self, obs: TensorDict) -> torch.Tensor:
        x = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        return nn.functional.mse_loss(self.estimate_phase(x), obs[self.phase_target_group])

    def _latent(self, x: torch.Tensor) -> torch.Tensor:
        """Head input for a flat actor vector: normalised obs (+ detached v_hat, + detached phase_hat)."""
        latent = self.obs_normalizer(x)
        if self.estimator is not None:
            latent = torch.cat((latent, self.estimate(x).detach()), dim=-1)
        if self.phase_estimator is not None:
            latent = torch.cat((latent, self.estimate_phase(x).detach()), dim=-1)
        return latent

    def get_latent(self, obs: TensorDict, masks=None, hidden_state=None) -> torch.Tensor:
        return self._latent(torch.cat([obs[g] for g in self.obs_groups], dim=-1))

    # ------------------------------------------------------------ routing
    def gate_probs(self, obs: TensorDict) -> torch.Tensor:
        """Gate probabilities [B, N] for an observation batch (with grad)."""
        return self.mlp.gate_probs(self.get_latent(obs))

    @torch.no_grad()
    def selected_expert(self, obs: TensorDict) -> torch.Tensor:
        """Argmax expert [B] under the current gate."""
        return torch.argmax(self.gate_probs(obs), dim=-1)

    @torch.no_grad()
    def routing_summary(self, obs: TensorDict) -> dict[str, torch.Tensor]:
        """Routing of a batch, for logging: probs [B,N], selected expert [B],
        expert means [B,N,A], raw actor vector [B,D]."""
        x = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        latent = self._latent(x)
        probs = self.mlp.gate_probs(latent)
        return {
            "probs": probs,
            "selected": torch.argmax(probs, dim=-1),
            "expert_means": self.mlp.expert_outputs(latent),
            "raw_obs": x,
        }

    # ------------------------------------------------------------ export
    def as_jit(self) -> nn.Module:
        return _JitMoeActor(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        raise NotImplementedError("MoE export is TorchScript only (as_jit)")


class _JitMoeActor(nn.Module):
    """Deployment policy: flat actor vector (B, D) -> deterministic actions.

    The same weights as training's forward pass (top-k renormalised, or the
    dense mixture), with the velocity estimator inside when the actor has one;
    no sampling, no critic, no simulator input.
    """

    def __init__(self, m: MoeActor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(m.obs_normalizer)
        self.gate = copy.deepcopy(m.mlp.gate)
        self.experts = copy.deepcopy(m.mlp.experts)
        self.deterministic_output = m.distribution.as_deterministic_output_module()
        self.top_k = m.top_k
        self.dense = m.routing == "dense"
        self.has_estimator = m.estimator is not None
        self.estimator = copy.deepcopy(m.estimator) if m.estimator is not None else nn.Identity()
        self.has_phase = m.phase_estimator is not None
        self.phase_estimator = copy.deepcopy(m.phase_estimator) if self.has_phase else nn.Identity()
        has_cols = self.has_estimator or self.has_phase
        cols = m.estimator_cols if has_cols else torch.zeros(0, dtype=torch.long)
        self.register_buffer("estimator_cols", cols.detach().clone().cpu())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.obs_normalizer(x)
        if self.has_estimator:
            latent = torch.cat((latent, self.estimator(x.index_select(-1, self.estimator_cols))), dim=-1)
        if self.has_phase:
            latent = torch.cat((latent, self.phase_estimator(x.index_select(-1, self.estimator_cols))), dim=-1)
        x = latent
        probs = torch.softmax(self.gate(x), dim=-1)
        if self.dense:
            w = probs
        else:
            top_vals, top_idx = torch.topk(probs, self.top_k, dim=-1)
            kept = torch.zeros_like(probs).scatter(-1, top_idx, top_vals)
            w = kept / kept.sum(dim=-1, keepdim=True)
        outs = torch.stack([e(x) for e in self.experts], dim=1)
        return self.deterministic_output(torch.sum(w.unsqueeze(-1) * outs, dim=1))

    @torch.jit.export
    def reset(self) -> None:
        pass


def experts_from_single_mlp(actor_sd: dict, num_experts: int) -> dict:
    """Map a single-MLP actor state dict (``mlp.<i>.*``) onto a MoE actor:
    every expert gets a copy of the MLP; non-``mlp`` entries (the std,
    normaliser and, from a ``VelocityEstimatorMLPModel`` donor, ``estimator.*``)
    are kept. The gate is absent and keeps its fresh init.

    With identical experts the routed mean equals the donor's for ANY gate,
    and the std is the donor's, so the warm-started policy is the donor
    policy exactly.
    """
    out = {}
    for k, v in actor_sd.items():
        if k.startswith("mlp."):
            rest = k[len("mlp."):]
            for i in range(num_experts):
                out[f"mlp.experts.{i}.{rest}"] = v.clone()
        else:
            out[k] = v
    return out
