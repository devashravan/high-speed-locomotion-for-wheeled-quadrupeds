"""PPO for the VPIES actor: scaffold KL, adaptive S-KL beta, velocity estimator.

``update()`` is rsl-rl 5.4.0's ``PPO.update`` (rsl-rl-lib==5.4.0 is pinned in
requirements.txt) with these additions, all from Ma et al. RA-L 2026:

* ``+ beta_k * mean KL(q_phi(z|x) || N(0,I))`` in the PPO loss (Eq. 5,
  Algorithm 1 line 13: the scaffold also gets the policy gradient through z).
* A velocity-estimator step per minibatch with its own optimizer (Eq. 21,
  Algorithm 1 line 16). f_V is excluded from the PPO optimizer AND from the
  PPO gradient clip, and its grads are cleared (set to None) after its step.
* The S-KL beta update once per iteration (Eqs. 6-10, Table II).
* The scaffold-input normalizer is updated once per iteration, after every
  minibatch update and before the storage is cleared, so a stored x_t maps to
  the same z_t during rollout and throughout all PPO epochs.

The rollout noise ``eps`` is drawn in ``act()`` and stored in the observation
TensorDict under ``scaffold_eps``; the update recomputes
``z = mu_new + sigma_new * eps`` with the SAME eps, so the PPO ratio is the
exact ratio of the eps-conditioned policy (Eq. 20) and the scaffold receives
the reparameterised policy gradient.

Unsupported here (raises): recurrent actor/critic, RND, symmetry.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from itertools import chain
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.utils import resolve_optimizer

from .model import SCAFFOLD_EPS_KEY, SCAFFOLD_OBS_GROUP, VEL_TARGET_OBS_GROUP, VpiesActor

_DEFAULT_LATENT_DIM = 12


class VpiesPPO(PPO):
    actor: VpiesActor

    def __init__(
        self,
        actor: VpiesActor,
        critic,
        storage,
        est_learning_rate: float = 1.0e-3,
        skl_eta_j: float = 1.0e-3,
        skl_s: float = 5.0e-2,
        skl_eta_kl: float = 5.0e-4,
        skl_tau0: float = 5.5,
        skl_kappa: float = 600.0,
        skl_beta_min: float = 0.01,
        skl_beta_max: float = 0.5,
        skl_beta0: float = 0.01,
        skl_signal: str = "full_batch",
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        if not isinstance(self._raw_actor, VpiesActor):
            raise TypeError("VpiesPPO needs a VpiesActor (actor.class_name)")
        if self.actor.is_recurrent or self.critic.is_recurrent:
            raise ValueError("VpiesPPO does not support recurrent models")
        if self.rnd is not None or self.symmetry is not None:
            raise ValueError("VpiesPPO does not support RND or symmetry")
        if skl_signal not in ("full_batch", "minibatch_mean"):
            raise ValueError(f"skl_signal must be 'full_batch' or 'minibatch_mean', got {skl_signal!r}")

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

        # S-KL state (Table II)
        self.skl_eta_j = skl_eta_j
        self.skl_s = skl_s
        self.skl_eta_kl = skl_eta_kl
        self.skl_tau0 = skl_tau0
        self.skl_kappa = skl_kappa
        self.skl_beta_min = skl_beta_min
        self.skl_beta_max = skl_beta_max
        self.skl_signal = skl_signal
        self.beta = float(skl_beta0)
        self.skl_iter = 0  # k in Eq. 9, counts PPO iterations of this run

    # ------------------------------------------------------- construction
    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPO:
        """Add the eps slot to the observation spec so RolloutStorage allocates it."""
        if cfg["actor"].get("use_scaffold", True):
            d_z = int(cfg["actor"].get("latent_dim", _DEFAULT_LATENT_DIM))
            obs = obs.clone()
            obs[SCAFFOLD_EPS_KEY] = torch.zeros(obs.batch_size[0], d_z, device=obs.device)
        return PPO.construct_algorithm(obs, env, cfg, device)

    # ------------------------------------------------------------ rollout
    def act(self, obs: TensorDict) -> torch.Tensor:
        """Draw eps ~ N(0, I) for this step; it is stored with the transition."""
        if self._raw_actor.use_scaffold:
            obs[SCAFFOLD_EPS_KEY] = torch.randn(
                obs.batch_size[0], self._raw_actor.latent_dim, device=self.device
            )
        return super().act(obs)

    # ------------------------------------------------------------- update
    def update(self) -> dict[str, float]:  # noqa: C901
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_scaffold_kl = 0.0
        mean_vel_loss = 0.0
        mb_delta_j = 0.0
        mb_kl = 0.0
        num_updates = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            num_updates += 1

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            # Recompute log-probs with the stored eps (Eq. 20)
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
                        param_group["lr"] = self.learning_rate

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

            # Scaffold KL (Eq. 5), weighted by the beta fixed for this iteration
            scaffold_kl = self.actor.scaffold_kl(batch.observations).mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy.mean()
                + self.beta * scaffold_kl
            )

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()  # f_V grads are None here, so they are skipped
            # Clip only what the PPO optimizer owns: f_V never enters the clip norm.
            nn.utils.clip_grad_norm_(self._ppo_actor_params, self.max_grad_norm)
            nn.utils.clip_grad_norm_(self._critic_params, self.max_grad_norm)
            self.optimizer.step()

            # Velocity estimator (Eq. 21): updates f_V only
            vel_loss = self._estimator_step(batch.observations)

            # Minibatch S-KL signals (only used when skl_signal == "minibatch_mean")
            if self.skl_signal == "minibatch_mean" and self._raw_actor.use_scaffold:
                dj, kl_sum, n = self._skl_signals(batch.observations, batch.actions, batch.advantages)
                mb_delta_j += dj / max(n, 1)
                mb_kl += kl_sum / max(n, 1)

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_scaffold_kl += scaffold_kl.item()
            mean_vel_loss += vel_loss

        num_updates = max(num_updates, 1)
        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "estimator/vel_mse": mean_vel_loss / num_updates,
        }

        # S-KL beta update, once per iteration (Eq. 10)
        if self._raw_actor.use_scaffold:
            if self.skl_signal == "full_batch":
                delta_j, kl_avg = self._full_batch_signals()
            else:
                delta_j, kl_avg = mb_delta_j / num_updates, mb_kl / num_updates
            tau = self.kl_target(self.skl_iter)
            self.beta = self.skl_beta_step(self.beta, delta_j, kl_avg, tau)
            loss_dict.update(
                {
                    "scaffold_kl": mean_scaffold_kl / num_updates,
                    "diag/skl_beta": self.beta,
                    "diag/skl_delta_J": delta_j,
                    "diag/skl_kl_avg": kl_avg,
                    "diag/skl_kl_target": tau,
                }
            )
            # Scaffold-input normalizer: once per iteration, after all minibatches
            self._raw_actor.update_scaffold_normalization(
                self.storage.observations[SCAFFOLD_OBS_GROUP].flatten(0, 1)
            )

        self.skl_iter += 1
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            loss_dict["diag/cuda_peak_mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 1e9

        self.storage.clear()
        return loss_dict

    # ------------------------------------------------------------ helpers
    def _estimator_step(self, obs: TensorDict) -> float:
        self.est_optimizer.zero_grad(set_to_none=True)
        pred = self._raw_actor.estimate_velocity(obs)
        target = obs[VEL_TARGET_OBS_GROUP]
        loss = (pred - target).square().sum(dim=-1).mean()  # Eq. 21: ||f_V - v||_2^2, batch mean
        loss.backward()
        if self.is_multi_gpu:
            for p in self._est_params:
                if p.grad is not None:
                    torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
                    p.grad /= self.gpu_world_size
        self.est_optimizer.step()
        self.est_optimizer.zero_grad(set_to_none=True)
        return loss.item()

    @torch.no_grad()
    def _skl_signals(
        self, obs: TensorDict, actions: torch.Tensor, advantages: torch.Tensor
    ) -> tuple[float, float, int]:
        """Sums over a batch: sum_t A_t (log pi(a|z=0) - log pi(a|z_q)) and sum_t KL_t."""
        actor = self._raw_actor
        actor(obs, stochastic_output=True)
        logp_q = actor.get_output_log_prob(actions)
        with actor.deployment_latent():
            actor(obs, stochastic_output=True)
            logp_p = actor.get_output_log_prob(actions)
        adv = advantages.reshape(-1)
        dj = (adv * (logp_p - logp_q)).sum().item()
        kl = actor.scaffold_kl(obs).sum().item()
        return dj, kl, adv.numel()

    @torch.no_grad()
    def _full_batch_signals(self) -> tuple[float, float]:
        """Eqs. 6-7 over the whole rollout with the post-update policy."""
        st = self.storage
        obs = st.observations.flatten(0, 1)
        actions = st.actions.flatten(0, 1)
        adv = st.advantages.flatten(0, 1)
        n = actions.shape[0]
        chunk = max(n // max(self.num_mini_batches, 1), 1)
        dj_sum, kl_sum, count = 0.0, 0.0, 0
        for s in range(0, n, chunk):
            dj, kl, c = self._skl_signals(obs[s : s + chunk], actions[s : s + chunk], adv[s : s + chunk])
            dj_sum += dj
            kl_sum += kl
            count += c
        if self.is_multi_gpu:
            t = torch.tensor([dj_sum, kl_sum, float(count)], device=self.device)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
            dj_sum, kl_sum, count = t[0].item(), t[1].item(), int(t[2].item())
        count = max(count, 1)
        return dj_sum / count, kl_sum / count

    def kl_target(self, k: int) -> float:
        """Eq. 9: tau_KL[k] = tau0 * exp(-k / kappa)."""
        return self.skl_tau0 * math.exp(-k / self.skl_kappa)

    def skl_beta_step(self, beta: float, delta_j: float, kl_avg: float, tau: float) -> float:
        """Eqs. 8 and 10."""
        d_j = self.skl_eta_j * math.tanh(delta_j / self.skl_s)
        d_kl = self.skl_eta_kl * (kl_avg - tau)
        return min(max(beta + d_j + d_kl, self.skl_beta_min), self.skl_beta_max)

    # ------------------------------------------------------ checkpointing
    def save(self) -> dict:
        saved = super().save()
        rng = {"torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        saved["vpies_state"] = {
            "beta": self.beta,
            "skl_iter": self.skl_iter,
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
                g["lr"] = self.learning_rate
            self.est_optimizer.load_state_dict(state["est_optimizer_state_dict"])
            self.beta = float(state["beta"])
        if cfg.get("iteration"):
            self.skl_iter = int(state["skl_iter"])
            rng = state.get("rng") or {}
            if "torch" in rng:
                torch.set_rng_state(rng["torch"].cpu())
            if "cuda" in rng and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        return load_iteration
