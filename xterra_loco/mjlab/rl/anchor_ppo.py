"""Teacher anchor for fine-tuning a fast policy into a robust one (Robust7.7).

Fine-tuning a trained policy on a new mixture of tasks forgets what it did
well on the states it no longer visits often (Wołczyk et al., "Fine-tuning
Reinforcement Learning Models is Secretly a Forgetting Mitigation Problem",
ICML 2024); a behaviour-cloning term toward the pre-trained policy on those
states is what keeps it. Here the states to keep are the fast flat dash of
the speed lane: the warm-start checkpoint (Speed6 ``model_1000``, 7.76 m/s
held) runs it well, and the robustness lanes must not pull it away.

How:

* the env publishes a per-step mask (observation group ``anchor_group``,
  ``mdp.observations.anchor_mask``, read by neither the actor nor the
  critic): 1 on speed-lane envs on the flat column with a fast stick;
* at the first update the actor is copied and frozen (the TEACHER): with
  ``--warm_start`` that is the warm-start policy, before PPO has changed it.
  The teacher is saved in every checkpoint and restored on ``--resume``;
* every update, BEFORE the PPO update (which clears the storage), one pass
  over the rollout mini-batches minimises
  ``beta * mean_masked( 0.5 * sum_a ((mu_s(o) - mu_T(o)) / sigma_T)^2 )``,
  the KL between the student and teacher Gaussians at the teacher's std,
  on the actor MLP only (the estimator keeps its own supervised loss), with
  its own Adam at the PPO learning rate;
* ``beta`` decays linearly from ``anchor_beta`` to ``anchor_beta_min`` over
  ``anchor_decay_updates`` updates.

Logged per update: ``anchor_kl`` (masked mean KL before the step),
``anchor_frac`` (share of samples under the mask), ``anchor_beta``.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .cat_ppo import CaTVelocityEstimatorPPO


def _teacher_std(model: nn.Module) -> torch.Tensor | None:
    """The actor's action std vector (state independent), or None."""
    dist = getattr(model, "distribution", None)
    if dist is None:
        return None
    if getattr(dist, "std_type", None) == "log" and hasattr(dist, "log_std_param"):
        lo, hi = dist.log_std_range
        return torch.exp(dist.log_std_param.detach().clamp(lo, hi))
    if hasattr(dist, "std_param"):
        lo, hi = dist.std_range
        return dist.std_param.detach().clamp(lo, hi)
    return None


class _AnchorMixin:
    """Teacher anchor for any rsl-rl PPO subclass (put it first in the bases)."""

    def __init__(
        self,
        actor,
        critic,
        storage,
        *,
        anchor_group: str = "anchor",
        anchor_beta: float = 1.0,
        anchor_beta_min: float = 0.1,
        anchor_decay_updates: int = 500,
        anchor_std_floor: float = 0.05,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.anchor_group = anchor_group
        self.anchor_beta = float(anchor_beta)
        self.anchor_beta_min = float(anchor_beta_min)
        self.anchor_decay_updates = max(int(anchor_decay_updates), 1)
        self.anchor_std_floor = float(anchor_std_floor)
        self.anchor_updates = 0
        self._teacher: nn.Module | None = None
        self._teacher_sigma: torch.Tensor | None = None
        raw = getattr(self, "_raw_actor", self.actor)
        self._anchor_params = [p for p in raw.mlp.parameters() if p.requires_grad]
        self.anchor_optimizer = torch.optim.Adam(self._anchor_params, lr=self.learning_rate)

    # ------------------------------------------------------------------ #
    def _raw(self) -> nn.Module:
        return getattr(self, "_raw_actor", self.actor)

    def _make_teacher(self) -> None:
        raw = self._raw()
        self._teacher = copy.deepcopy(raw).eval()
        for p in self._teacher.parameters():
            p.requires_grad_(False)
        sigma = _teacher_std(raw)
        if sigma is None:
            sigma = torch.ones(raw.mlp[-1].out_features, device=self.device)
        self._teacher_sigma = sigma.clamp(min=self.anchor_std_floor).to(self.device)

    def beta(self) -> float:
        r = min(self.anchor_updates / self.anchor_decay_updates, 1.0)
        return self.anchor_beta + r * (self.anchor_beta_min - self.anchor_beta)

    def _anchor_pass(self) -> dict[str, float]:
        if self._teacher is None:
            self._make_teacher()
        raw = self._raw()
        beta = self.beta()
        for g in self.anchor_optimizer.param_groups:
            g["lr"] = self.learning_rate
        kl_sum, mask_sum, n_sum = 0.0, 0.0, 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, 1):
            obs = batch.observations
            if self.anchor_group not in obs.keys():
                raise KeyError(f"anchor: observation group {self.anchor_group!r} missing from the env")
            mask = obs[self.anchor_group][..., 0].float()
            n_sum += int(mask.numel())
            m = float(mask.sum())
            mask_sum += m
            if m < 1.0:
                continue
            with torch.no_grad():
                mu_t = self._teacher(obs)
            mu_s = raw(obs)
            z = (mu_s - mu_t) / self._teacher_sigma
            kl = 0.5 * (z * z).sum(dim=-1)
            loss = (kl * mask).sum() / mask.sum()
            kl_sum += float(loss.detach()) * m
            if beta > 0.0:
                self.anchor_optimizer.zero_grad()
                (beta * loss).backward()
                nn.utils.clip_grad_norm_(self._anchor_params, self.max_grad_norm)
                self.anchor_optimizer.step()
        self.anchor_updates += 1
        return {"anchor_kl": kl_sum / max(mask_sum, 1.0), "anchor_frac": mask_sum / max(n_sum, 1),
                "anchor_beta": beta}

    def update(self) -> dict[str, float]:
        stats = self._anchor_pass()
        loss_dict = super().update()
        loss_dict.update(stats)
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        if self._teacher is not None:
            saved["anchor_teacher_state_dict"] = self._teacher.state_dict()
            saved["anchor_teacher_sigma"] = self._teacher_sigma
        saved["anchor_optimizer_state_dict"] = self.anchor_optimizer.state_dict()
        saved["anchor_updates"] = int(self.anchor_updates)
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        # Warm start (not a resume): the teacher is made from the loaded actor at
        # the first update. Resume of an anchored run: restore teacher and decay.
        if resume and "anchor_teacher_state_dict" in loaded_dict:
            self._make_teacher()
            self._teacher.load_state_dict(loaded_dict["anchor_teacher_state_dict"])
            self._teacher_sigma = loaded_dict["anchor_teacher_sigma"].to(self.device)
            self.anchor_updates = int(loaded_dict.get("anchor_updates", 0))
            if "anchor_optimizer_state_dict" in loaded_dict:
                self.anchor_optimizer.load_state_dict(loaded_dict["anchor_optimizer_state_dict"])
        return resume


class AnchoredCaTVelocityEstimatorPPO(_AnchorMixin, CaTVelocityEstimatorPPO):
    """:class:`CaTVelocityEstimatorPPO` + the teacher anchor."""
