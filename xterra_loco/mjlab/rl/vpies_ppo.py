"""PPO for the VPIES actor (no scaffold): stock PPO + velocity estimator.

``update()`` is rsl-rl 5.4.0's ``PPO.update`` (rsl-rl-lib==5.4.0 is pinned in
requirements.txt) with one addition from Ma et al. RA-L 2026:

* A velocity-estimator step per minibatch with its own optimizer (Eq. 21,
  Algorithm 1 line 16). f_V is excluded from the PPO optimizer AND from the
  PPO gradient clip, and its grads are cleared (set to None) after its step.
  With the actor's ``mirror`` on, the step averages the loss on the history
  and on its mirror image (target vy flipped).

A param group may carry an ``lr_scale``: its rate is the adaptive rate times
that scale (1 when absent).

Checkpoints also carry the adaptive learning rate, the estimator optimizer and
the RNG state, so a ``--resume`` continues exactly where the run stopped.

Unsupported here (raises): recurrent actor/critic, RND, symmetry.
"""

from __future__ import annotations

from itertools import chain

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.utils import resolve_optimizer

from .vpies import VEL_TARGET_OBS_GROUP, VpiesActor


class VpiesPPO(PPO):
    actor: VpiesActor

    def __init__(
        self,
        actor: VpiesActor,
        critic,
        storage,
        est_learning_rate: float = 1.0e-3,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        if not isinstance(self._raw_actor, VpiesActor):
            raise TypeError("VpiesPPO needs a VpiesActor (actor.class_name)")
        if self.actor.is_recurrent or self.critic.is_recurrent:
            raise ValueError("VpiesPPO does not support recurrent models")
        if self.rnd is not None or self.symmetry is not None:
            raise ValueError("VpiesPPO does not support RND or symmetry")

        # PPO optimizer WITHOUT f_V: rebuild over actor+critic minus the estimator.
        est_ids = {id(p) for p in self._raw_actor.velocity_estimator.parameters()}
        self._ppo_actor_params = [p for p in self._raw_actor.parameters() if id(p) not in est_ids]
        self._critic_params = list(self._raw_critic.parameters())
        self._optimizer_name = kwargs.get("optimizer", "adam")
        self.optimizer = resolve_optimizer(self._optimizer_name)(
            chain(self._ppo_actor_params, self._critic_params), lr=self.learning_rate
        )
        self._est_params = list(self._raw_actor.velocity_estimator.parameters())
        self.est_optimizer = torch.optim.Adam(self._est_params, lr=est_learning_rate)

    # ------------------------------------------------------------- update
    def update(self) -> dict[str, float]:  # noqa: C901
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_vel_loss = 0.0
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

            # Adaptive learning rate (stock rsl-rl 5.4.0)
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
                self.reduce_parameters()  # f_V grads are None here, so they are skipped
            # Clip only what the PPO optimizer owns: f_V never enters the clip norm.
            nn.utils.clip_grad_norm_(self._ppo_actor_params, self.max_grad_norm)
            nn.utils.clip_grad_norm_(self._critic_params, self.max_grad_norm)
            self.optimizer.step()

            # Velocity estimator (Eq. 21): updates f_V only
            mean_vel_loss += self._estimator_step(batch.observations)

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()

        num_updates = max(num_updates, 1)
        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "estimator/vel_mse": mean_vel_loss / num_updates,
        }
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            loss_dict["diag/cuda_peak_mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 1e9

        self.storage.clear()
        return loss_dict

    # ------------------------------------------------------------ helpers
    def _estimator_step(self, obs: TensorDict) -> float:
        self.est_optimizer.zero_grad(set_to_none=True)
        actor = self._raw_actor
        pred = actor.estimate_velocity(obs)
        target = obs[VEL_TARGET_OBS_GROUP]
        loss = (pred - target).square().sum(dim=-1).mean()  # Eq. 21: ||f_V - v||_2^2, batch mean
        if actor.mirror:
            # The mirror branch feeds f_V mirrored histories; teach it those
            # too (mirrored velocity = vy flipped).
            pred_m = actor.estimate_velocity(obs, mirrored=True)
            loss_m = (pred_m - target * actor.mirror_vel_sgn).square().sum(dim=-1).mean()
            loss = 0.5 * (loss + loss_m)
        loss.backward()
        if self.is_multi_gpu:
            for p in self._est_params:
                if p.grad is not None:
                    torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
                    p.grad /= self.gpu_world_size
        self.est_optimizer.step()
        self.est_optimizer.zero_grad(set_to_none=True)
        return loss.item()

    # ------------------------------------------------------ checkpointing
    def save(self) -> dict:
        saved = super().save()
        rng = {"torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        saved["vpies_state"] = {
            # rsl-rl does not save its adaptive LR: without this a resume
            # resets it to the cfg value at the first KL adjustment.
            "learning_rate": self.learning_rate,
            "est_optimizer_state_dict": self.est_optimizer.state_dict(),
            "rng": rng,
        }
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        state = loaded_dict.get("vpies_state")
        if state is None:
            return load_iteration
        cfg = load_cfg if load_cfg is not None else {"optimizer": True, "iteration": True}
        if cfg.get("optimizer"):
            self.learning_rate = float(state["learning_rate"])
            for g in self.optimizer.param_groups:
                g["lr"] = self.learning_rate * g.get("lr_scale", 1.0)
            self.est_optimizer.load_state_dict(state["est_optimizer_state_dict"])
        if cfg.get("iteration"):
            rng = state.get("rng") or {}
            if "torch" in rng:
                torch.set_rng_state(rng["torch"].cpu())
            if "cuda" in rng and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        return load_iteration
