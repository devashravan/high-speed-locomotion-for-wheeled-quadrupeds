"""PPO for the velocity-estimator actor (``velocity_estimator.py``).

Stock rsl-rl PPO plus a supervised pass per update that trains
``actor.estimator`` against the ``estimator_target`` obs group, with its own
Adam, and the optional wheel feed-forward ramp.

Opt-in (hw-clean, ported from Arpit's ``MoePPO``; defaults leave PPO unchanged):

* ``project_std``: clamp the std into its range after every update
  (:func:`.std_unfreeze.project_std`), with optional wheel / leg caps;
* mean-action envs (:meth:`set_mean_action_envs`, wired by the runner when the
  speed curriculum keeps an exam group): those envs act with the policy mean,
  so the exam scores the deployed policy; their advantages are zeroed after
  normalisation, so they do not enter the surrogate loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO

from .std_unfreeze import project_std
from .velocity_estimator import VelocityEstimatorMLPModel


class VelocityEstimatorPPO(PPO):
    """Stock PPO plus a supervised pass that trains ``actor.estimator``.

    The estimate is detached inside the actor, so the PPO loss never reaches
    the estimator; it gets its own Adam and its own epochs over the same
    rollout mini-batches, run before PPO's update clears the storage.
    """

    def __init__(self, actor, critic, storage, *, estimator_learning_rate: float = 1e-3,
                 project_std: bool = False, wheel_action_ids: tuple[int, ...] = (3, 7, 11, 15),
                 wheel_std_max: float | None = None, leg_std_max: float | None = None, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.project_std = bool(project_std)
        self.wheel_action_ids = tuple(int(i) for i in wheel_action_ids)
        self.wheel_std_max = wheel_std_max
        self.leg_std_max = leg_std_max
        if (wheel_std_max is not None or leg_std_max is not None) and not self.project_std:
            raise ValueError("wheel_std_max / leg_std_max need project_std=True")
        self._mean_action_envs = None
        if not isinstance(self._raw_actor, VelocityEstimatorMLPModel):
            raise TypeError("VelocityEstimatorPPO requires an VelocityEstimatorMLPModel actor.")
        self.estimator_optimizer = torch.optim.Adam(
            self._raw_actor.estimator.parameters(), lr=estimator_learning_rate
        )
        ff = self._raw_actor.wheel_ff
        self._ff_ramp = max(1, int(ff.get("ramp_updates", 500))) if ff else 0
        self._ff_updates = 0
        self._raw_actor.set_ff_alpha(0.0)

    def _advance_ff(self) -> None:
        if self._ff_ramp:
            self._ff_updates += 1
            self._raw_actor.set_ff_alpha(min(1.0, self._ff_updates / self._ff_ramp))

    # ------------------------------------------------------- mean-action envs
    def set_mean_action_envs(self, get_mask) -> None:
        """``get_mask()`` -> bool [num_envs] of envs acting with the policy mean (or None)."""
        self._mean_action_envs = get_mask

    def _mean_mask(self):
        if self._mean_action_envs is None:
            return None
        m = self._mean_action_envs()
        if m is None or not bool(m.any()):
            return None
        if self.normalize_advantage_per_mini_batch:
            raise ValueError("mean-action envs need whole-batch advantage normalisation")
        return m

    def act(self, obs):
        actions = super().act(obs)
        m = self._mean_mask()
        if m is None:
            return actions
        actions = torch.where(m.unsqueeze(-1), self.actor.output_mean.detach(), actions)
        self.transition.actions = actions
        self.transition.actions_log_prob = self.actor.get_output_log_prob(actions).detach()
        return actions

    def compute_returns(self, obs) -> None:
        super().compute_returns(obs)
        m = self._mean_mask()
        if m is not None:
            self.storage.advantages[:, m] = 0.0

    # ----------------------------------------------------------------- update
    def update(self) -> dict[str, float]:
        est = self._raw_actor
        total, n = 0.0, 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            loss = est.estimator_loss(batch.observations)
            self.estimator_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(est.estimator.parameters(), self.max_grad_norm)
            self.estimator_optimizer.step()
            total += loss.item()
            n += 1
        loss_dict = super().update()
        loss_dict["estimator"] = total / max(n, 1)
        if self.project_std:
            project_std(self._raw_actor.distribution, self.wheel_action_ids, self.wheel_std_max, self.leg_std_max)
        # Alpha changes only BETWEEN updates, so a rollout and its PPO update see
        # the same feed-forward.
        self._advance_ff()
        if self._ff_ramp:
            loss_dict["wheel_ff_alpha"] = self._raw_actor.ff_alpha
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        saved["estimator_optimizer_state_dict"] = self.estimator_optimizer.state_dict()
        if self._ff_ramp:
            saved["wheel_ff_updates"] = int(self._ff_updates)
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        want_opt = load_cfg is None or load_cfg.get("optimizer")
        if want_opt and "estimator_optimizer_state_dict" in loaded_dict:
            self.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
        # The ramp follows the iteration counter: a resume continues it (alpha
        # comes back with the actor state dict), a warm start begins at 0.
        if self._ff_ramp:
            if resume:
                self._ff_updates = int(loaded_dict.get("wheel_ff_updates", 0))
            else:
                self._ff_updates = 0
                self._raw_actor.set_ff_alpha(0.0)
        return resume
