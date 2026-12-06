"""PPO for the split-head actor (``split_head.py``).

A standalone copy of ``VpiesPPO`` + ``SplitVpiesPPO`` (``vpies_ppo.py``,
``split_vpies_ppo.py``) for the split head's single estimator; those files
stay as they are. ``update()`` is rsl-rl 5.4.0's ``PPO.update`` with:

* Estimator steps with their own Adam (``est_learning_rate``), one per
  minibatch, in a pass of their own after the PPO epochs (same epochs and
  minibatch count). The leg estimator is left out of the PPO optimizer AND
  its gradient clip. The heads read its outputs, so a step inside the PPO
  loop moved the policy between minibatches, which the adaptive rate's KL
  check charged to the PPO step (the likely reason run 2026-11-29_01-39-32's
  rate sat on its 1e-5 floor in ~60 % of updates from iteration ~1000). After
  the epochs, the next rollout's distribution already includes the new
  estimator.
  Its loss: the summed MSE of (vx_leg, vy, h, g_x, g_y) against
  ``leg_est_target`` plus ``contact_loss_coef`` x the BCE of the 4 contact
  logits against ``wheel_contact_target``. With the actor's ``mirror`` on, the
  loss is averaged with the one on the mirrored history (labels permuted and
  signed by ``mirror_est_idx`` / ``mirror_est_sgn``). Per-output errors are
  logged under ``estimator/``.
* Frozen parameters (the wheel head in stage 1) are in neither optimizer.
* ``leg_lr_scale`` scales the PPO rate of the leg head against everything
  else (wheel head, action std, critic); a param group's rate is the adaptive
  rate times its ``lr_scale``. At 1 the optimizer keeps one param group.
* The action std is projected into the distribution's range after every
  update (``project_std_into_range``: a std past the clamp gets no gradient
  and would stay there), and ``leg_std_floor`` (floor, hold_until, zero_at)
  raises the lower end for the 12 leg dims: ``floor`` up to update
  ``hold_until``, then linearly to 0 at ``zero_at``.

Checkpoints also carry the adaptive learning rate, the estimator optimizer,
the update count and the RNG state, so a ``--resume`` continues exactly where
the run stopped.

Unsupported here (raises): recurrent actor/critic, RND, symmetry.
"""

from __future__ import annotations

from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.utils import resolve_optimizer

from .split_head import EST_REGRESSION_DIM, SplitHeadActor
from .split_vpies_ppo import project_std_into_range

_REGRESSION_NAMES = ("vx_leg", "vy", "height", "gx", "gy")


class SplitHeadPPO(PPO):
    actor: SplitHeadActor

    def __init__(
        self,
        actor: SplitHeadActor,
        critic,
        storage,
        est_learning_rate: float = 1.0e-3,
        leg_lr_scale: float = 1.0,
        leg_std_floor: tuple[float, int, int] = (0.0, 0, 0),
        contact_loss_coef: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        if not isinstance(self._raw_actor, SplitHeadActor):
            raise TypeError("SplitHeadPPO needs a SplitHeadActor (actor.class_name)")
        if self.actor.is_recurrent or self.critic.is_recurrent:
            raise ValueError("SplitHeadPPO does not support recurrent models")
        if self.rnd is not None or self.symmetry is not None:
            raise ValueError("SplitHeadPPO does not support RND or symmetry")
        if not 0.0 < leg_lr_scale <= 1.0:
            raise ValueError(f"leg_lr_scale must be in (0, 1], got {leg_lr_scale}")
        floor, hold_until, zero_at = leg_std_floor
        if floor < 0.0 or (floor > 0.0 and not 0 <= hold_until < zero_at):
            raise ValueError(f"leg_std_floor needs floor 0 (off) or 0 <= hold_until < zero_at, got {leg_std_floor}")
        if contact_loss_coef < 0.0:
            raise ValueError(f"contact_loss_coef must be >= 0, got {contact_loss_coef}")
        self.leg_lr_scale = float(leg_lr_scale)
        self.leg_std_floor = (float(floor), int(hold_until), int(zero_at))
        self.contact_loss_coef = float(contact_loss_coef)
        self.num_updates = 0

        # Rebuild both optimizers: PPO over the trainable actor + critic minus
        # the estimator, the estimator Adam over the estimator alone.
        raw = self._raw_actor
        est_ids = {id(p) for p in raw.policy.leg_estimator.parameters()}
        self._ppo_actor_params = [p for p in raw.parameters() if id(p) not in est_ids and p.requires_grad]
        self._critic_params = list(self._raw_critic.parameters())
        self._optimizer_name = kwargs.get("optimizer", "adam")
        optimizer_cls = resolve_optimizer(self._optimizer_name)
        if self.leg_lr_scale == 1.0:
            self.optimizer = optimizer_cls(chain(self._ppo_actor_params, self._critic_params), lr=self.learning_rate)
        else:
            leg_ids = {id(p) for p in raw.policy.leg_mlp.parameters()}
            leg = [p for p in self._ppo_actor_params if id(p) in leg_ids]
            rest = [p for p in self._ppo_actor_params if id(p) not in leg_ids] + self._critic_params
            self.optimizer = optimizer_cls(
                [
                    {"params": leg, "lr": self.learning_rate * self.leg_lr_scale, "lr_scale": self.leg_lr_scale},
                    {"params": rest, "lr": self.learning_rate, "lr_scale": 1.0},
                ],
                lr=self.learning_rate,
            )
        self._est_params = list(raw.policy.leg_estimator.parameters())
        self.est_optimizer = torch.optim.Adam(self._est_params, lr=est_learning_rate)

    # ------------------------------------------------------------- update
    def update(self) -> dict[str, float]:  # noqa: C901
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        est_sums: dict[str, float] = {}
        num_updates = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            num_updates += 1

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            self.actor(batch.observations, stochastic_output=True)
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = self.critic(batch.observations)
            distribution_params = tuple(self.actor.output_distribution_params)
            entropy = self.actor.output_entropy

            # Adaptive learning rate (stock rsl-rl 5.4.0, plus lr_scale)
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate * param_group.get("lr_scale", 1.0)

            # Surrogate loss (stock)
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value loss (stock)
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()  # estimator grads are None here, so they are skipped
            # Clip only what the PPO optimizer owns: the estimator never enters the clip norm.
            nn.utils.clip_grad_norm_(self._ppo_actor_params, self.max_grad_norm)
            nn.utils.clip_grad_norm_(self._critic_params, self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()

        # Leg estimator: its own pass, after the PPO epochs (module docstring).
        num_est = 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            num_est += 1
            for k, v in self._estimator_step(batch.observations).items():
                est_sums[k] = est_sums.get(k, 0.0) + v

        num_updates = max(num_updates, 1)
        num_est = max(num_est, 1)
        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
        }
        for k, v in est_sums.items():
            loss_dict[f"estimator/{k}"] = v / num_est
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            loss_dict["diag/cuda_peak_mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 1e9
        loss_dict.update(self._extra_passes())

        self.storage.clear()

        project_std_into_range(self._raw_actor)
        floor = self.current_leg_std_floor()
        if floor > 0.0:
            self._apply_leg_std_floor(floor)
        self.num_updates += 1
        if self.leg_std_floor[0] > 0.0:
            loss_dict["leg_std_floor"] = floor
        return loss_dict

    # ------------------------------------------------------------ helpers
    def _extra_passes(self) -> dict[str, float]:
        """Hook for subclasses: more passes over this rollout, after the PPO
        epochs and the estimator pass, before the storage is cleared. Returns
        entries for the loss dict."""
        return {}

    def current_leg_std_floor(self) -> float:
        """The leg std floor for the update about to finish."""
        floor, hold_until, zero_at = self.leg_std_floor
        if floor <= 0.0 or self.num_updates >= zero_at:
            return 0.0
        if self.num_updates <= hold_until:
            return floor
        return floor * (zero_at - self.num_updates) / (zero_at - hold_until)

    def _apply_leg_std_floor(self, floor: float) -> None:
        actor = self._raw_actor
        p = actor._std_tensor()
        legs = ~actor.wheel_action_mask
        lo = floor if actor.distribution.std_type == "scalar" else float(torch.log(torch.tensor(floor)))
        with torch.no_grad():
            p[legs] = torch.clamp(p[legs], min=lo)

    def _estimator_losses(self, pred: torch.Tensor, reg: torch.Tensor, contact: torch.Tensor):
        """(loss, per-output regression MSE (5,), contact BCE, contact accuracy)."""
        r = EST_REGRESSION_DIM
        mse = (pred[:, :r] - reg).square().mean(dim=0)
        bce = F.binary_cross_entropy_with_logits(pred[:, r:], contact)
        acc = ((pred[:, r:] > 0.0).float() == contact).float().mean()
        return mse.sum() + self.contact_loss_coef * bce, mse, bce, acc

    def _estimator_step(self, obs: TensorDict) -> dict[str, float]:
        self.est_optimizer.zero_grad(set_to_none=True)
        actor = self._raw_actor
        reg = obs[actor.leg_est_target_group]
        contact = obs[actor.wheel_contact_target_group]
        loss, mse, bce, acc = self._estimator_losses(actor.estimate(obs), reg, contact)
        if actor.mirror:
            # The mirror branch feeds the estimator mirrored histories; teach
            # it those too (labels mirrored the same way as its outputs).
            r = EST_REGRESSION_DIM
            label = torch.cat([reg, contact], dim=-1).index_select(-1, actor.mirror_est_idx) * actor.mirror_est_sgn
            loss_m, mse_m, bce_m, acc_m = self._estimator_losses(
                actor.estimate(obs, mirrored=True), label[:, :r], label[:, r:]
            )
            loss = 0.5 * (loss + loss_m)
            mse, bce, acc = 0.5 * (mse + mse_m), 0.5 * (bce + bce_m), 0.5 * (acc + acc_m)
        loss.backward()
        if self.is_multi_gpu:
            for p in self._est_params:
                if p.grad is not None:
                    torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
                    p.grad /= self.gpu_world_size
        self.est_optimizer.step()
        self.est_optimizer.zero_grad(set_to_none=True)
        out = {"loss": loss.item(), "contact_bce": bce.item(), "contact_acc": acc.item()}
        for name, v in zip(_REGRESSION_NAMES, mse.tolist()):
            out[f"mse_{name}"] = v
        return out

    # ------------------------------------------------------ checkpointing
    def save(self) -> dict:
        saved = super().save()
        rng = {"torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        saved["split_head_state"] = {
            # rsl-rl does not save its adaptive LR: without this a resume
            # resets it to the cfg value at the first KL adjustment.
            "learning_rate": self.learning_rate,
            "est_optimizer_state_dict": self.est_optimizer.state_dict(),
            "num_updates": self.num_updates,
            "rng": rng,
        }
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        state = loaded_dict.get("split_head_state")
        if state is None:
            return load_iteration
        cfg = load_cfg if load_cfg is not None else {"optimizer": True, "iteration": True}
        if cfg.get("optimizer"):
            self.learning_rate = float(state["learning_rate"])
            for g in self.optimizer.param_groups:
                g["lr"] = self.learning_rate * g.get("lr_scale", 1.0)
            self.est_optimizer.load_state_dict(state["est_optimizer_state_dict"])
        if cfg.get("iteration"):
            self.num_updates = int(state["num_updates"])
            rng = state.get("rng") or {}
            if "torch" in rng:
                torch.set_rng_state(rng["torch"].cpu())
            if "cuda" in rng and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        return load_iteration
