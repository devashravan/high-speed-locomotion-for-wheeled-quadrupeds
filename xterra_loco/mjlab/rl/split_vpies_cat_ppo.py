"""Constraints as Terminations (CaT; Chane-Sane et al., IROS 2024) on top of
the split-head VPIES PPO (``split_vpies_ppo.py``).

The env publishes a per-step termination probability ``delta`` in [0, p_max]
in its own observation group (``cat_group``, term
``mdp.observations.cat_constraint_delta``), which neither the actor, the
critic nor ``deploy.yaml`` reads. CaT treats a constraint violation as a
stochastic termination with probability ``delta``; this implements its
expectation without resetting anything:

* the positive part of the step reward is scaled by ``(1 - delta)``
  (penalties stay whole: scaling a negative reward down would pay for the
  violation);
* the bootstrap through that step is scaled by ``(1 - delta)`` **only where
  the next value is positive**: ``(1 - delta) max(V', 0) + min(V', 0)``.
  Cutting a negative future would raise the return, i.e. pay for violating
  the constraint exactly in the states that are already going badly (near a
  fall, under a push). branch rith-run's ``rl/cat_ppo.py`` scales V' whole;
  this is the one change against it. The GAE trace through that step uses
  the same factor.

So a violation costs (a share of) everything good that would have followed
it, which makes CaT a near-hard constraint rather than one more weighted
penalty. ``delta`` is the probability of the step whose RESULT violates (the
observation after the step); it is zeroed on steps that really ended.
"""

from __future__ import annotations

import torch

from .split_vpies_ppo import SplitVpiesPPO


class SplitVpiesCatPPO(SplitVpiesPPO):
    """:class:`SplitVpiesPPO` + CaT soft terminations (see the module docstring)."""

    def __init__(self, actor, critic, storage, *, cat_group: str = "cat", **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.cat_group = cat_group
        st = self.storage
        self._cat_delta = torch.zeros(st.num_transitions_per_env, st.num_envs, 1, device=self.device)
        self._cat_sum = 0.0
        self._cat_n = 0

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        if self.cat_group not in obs.keys():
            raise KeyError(f"CaT: observation group {self.cat_group!r} missing from the env")
        delta = obs[self.cat_group][..., 0].to(rewards.device).clamp(0.0, 1.0)
        delta = torch.where(dones.bool(), torch.zeros_like(delta), delta)
        self._cat_delta[self.storage.step].copy_(delta.view(-1, 1))
        self._cat_sum += float(delta.mean())
        self._cat_n += 1
        rewards = torch.where(rewards > 0.0, rewards * (1.0 - delta), rewards)
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs) -> None:
        st = self.storage
        critic_hidden_state = self.critic.get_hidden_state()
        last_values = self.critic(obs).detach()
        self.critic.reset(hidden_state=critic_hidden_state)
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            alive = 1.0 - st.dones[step].float()
            # Survive the soft termination only where it would cut a positive future.
            survive = torch.where(next_values > 0.0, 1.0 - self._cat_delta[step], torch.ones_like(next_values))
            cont = alive * survive
            delta = st.rewards[step] + cont * self.gamma * next_values - st.values[step]
            advantage = delta + cont * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        st.advantages = st.returns - st.values
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    def update(self) -> dict[str, float]:
        loss_dict = super().update()
        loss_dict["cat_delta_mean"] = self._cat_sum / max(self._cat_n, 1)
        self._cat_sum, self._cat_n = 0.0, 0
        return loss_dict
